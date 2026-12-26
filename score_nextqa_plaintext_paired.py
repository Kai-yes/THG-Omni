#!/usr/bin/env python3
"""CPU-only, post-hoc paired analysis of frozen NExT-QA predictions."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np

FILES = {
    'No Graph': ('s15_graph_controls_v1/thg_no_graph/nextqa_thg_no_graph_test_8564.json', 'thg_no_graph'),
    'Matched Graph': ('s14_identity_temporal_ablation_v1/thg_matched_graph/nextqa_thg_matched_graph_test_8564.json', 'thg_matched_graph'),
    'Plain-text': ('s22_plaintext_comparison_v1/thg_plaintext_graph/nextqa_thg_plaintext_graph_test_8564.json', 'thg_plaintext_graph'),
}
EXPECTED_CORRECT = {'No Graph': 6517, 'Matched Graph': 6555, 'Plain-text': 6565}
TYPES = ['CH', 'CW', 'TC', 'TN', 'TP', 'DC', 'DL', 'DO']


def cluster_resamples(n_video, delta_video, repetitions, seed):
    rng = np.random.default_rng(seed)
    estimates = np.empty((repetitions, len(delta_video)), dtype=np.float64)
    for start in range(0, repetitions, 256):
        stop = min(start + 256, repetitions)
        index = rng.integers(0, len(n_video), size=(stop - start, len(n_video)))
        denominator = n_video[index].sum(axis=1)
        for j, dv in enumerate(delta_video):
            estimates[start:stop, j] = 100 * dv[index].sum(axis=1) / denominator
    return estimates


def cluster_swap_pvalue(delta_video, repetitions, seed):
    delta = np.asarray(delta_video, dtype=np.int64)
    delta = delta[delta != 0]
    if not len(delta):
        return 1.0, 'exact_video_label_swap', 1
    observed = abs(int(delta.sum()))
    if len(delta) <= 16:
        total, extreme = 1 << len(delta), 0
        for start in range(0, total, 256):
            numbers = np.arange(start, min(start + 256, total), dtype=np.uint64)
            bits = (numbers[:, None] >> np.arange(len(delta), dtype=np.uint64)) & 1
            signs = 2 * bits.astype(np.int8) - 1
            extreme += int((np.abs(signs @ delta) >= observed).sum())
        return extreme / total, 'exact_video_label_swap', total
    rng, extreme = np.random.default_rng(seed), 0
    for start in range(0, repetitions, 256):
        size = min(256, repetitions - start)
        signs = 2 * rng.integers(0, 2, size=(size, len(delta)), dtype=np.int8) - 1
        extreme += int((np.abs(signs @ delta) >= observed).sum())
    return (extreme + 1) / (repetitions + 1), 'monte_carlo_video_label_swap', repetitions


def holm_adjust(values):
    values = np.asarray(values, dtype=float)
    result, running = np.empty(len(values), dtype=float), 0.0
    for rank, index in enumerate(np.argsort(values, kind='stable')):
        running = max(running, (len(values) - rank) * values[index])
        result[index] = min(1.0, running)
    return result.tolist()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=Path.cwd())
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--permutations', type=int, default=10000)
    p.add_argument('--seed', type=int, default=20261127)
    args = p.parse_args()
    if min(args.bootstrap, args.permutations) < 100:
        raise ValueError('Use at least 100 draws; defaults are 10000.')
    root = args.project_root.resolve()
    base = root / 'outputs/nextqa'
    out = base / 's25_plaintext_paired_statistics_v1'
    spec = importlib.util.spec_from_file_location('s02_plaintext_scoring', root / 'scripts/nextqa/S02_score_nextqa.py')
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)

    def index(path):
        rows = scorer.load_rows(path)
        indexed = {scorer.sample_id(row): row for row in rows}
        if len(rows) != len(indexed):
            raise ValueError(f'Duplicate question IDs: {path}')
        return indexed

    manifest = index(base / 's00_frozen_manifest/nextqa_test_8564.json')
    answers = index(base / 's00_frozen_manifest/nextqa_test_8564_answers.json')
    if len(manifest) != 8564 or manifest.keys() != answers.keys():
        raise ValueError('Expected the same frozen 8564 questions.')
    ids = sorted(manifest)
    video_ids = np.array([str(manifest[sid]['video_id']) for sid in ids])
    if len(np.unique(video_ids)) != 1000:
        raise ValueError('Expected 1000 test videos.')
    types = np.array([manifest[sid]['question_type'] for sid in ids])
    if set(types) != set(TYPES):
        raise ValueError('Missing or unexpected question types.')
    gold = [scorer.normalize_gold(answers[sid]) for sid in ids]
    correct, invalid = {}, {}
    for name, (relative, condition) in FILES.items():
        predictions = index(base / relative)
        if predictions.keys() != manifest.keys():
            raise ValueError(f'Question IDs differ: {name}')
        if any(predictions[sid].get('condition') != condition for sid in ids):
            raise ValueError(f'Unexpected condition: {name}')
        values = [scorer.normalize_prediction(predictions[sid].get('prediction')) for sid in ids]
        ok = np.array([value == answer for value, answer in zip(values, gold)], dtype=bool)
        correct[name] = ok
        invalid[name] = sum(value is None for value in values)
        if int(ok.sum()) != EXPECTED_CORRECT[name]:
            raise ValueError(f'{name}: saved predictions differ from the supplied result series; do not mix series.')
        print(f'{name:16s} {int(ok.sum())}/8564 = {100*ok.mean():.4f}% | invalid={invalid[name]}', flush=True)

    subsets = [('Overall', np.ones(len(ids), dtype=bool))]
    subsets += [(name, np.isin(types, members)) for name, members in [
        ('Causal', ['CH', 'CW']), ('Temporal', ['TC', 'TN', 'TP']),
        ('Descriptive', ['DC', 'DL', 'DO'])]]
    subsets += [(name, types == name) for name in TYPES]
    paired, summary = [], []
    comparators = ['Matched Graph', 'No Graph']
    for number, (subset, mask) in enumerate(subsets):
        v, inverse = np.unique(video_ids[mask], return_inverse=True)
        n_video = np.bincount(inverse)
        target = correct['Plain-text'][mask]
        dvs = np.array([
            np.bincount(inverse, weights=(target.astype(int) - correct[c][mask].astype(int)),
                        minlength=len(v)).astype(np.int64) for c in comparators
        ])
        estimates = cluster_resamples(n_video, dvs, args.bootstrap, args.seed + number)
        for name in FILES:
            ok = correct[name][mask]
            summary.append(dict(Subset=subset, Condition=name, Questions=int(mask.sum()),
                                Videos=len(v), Correct=int(ok.sum()), Accuracy_percent=100*float(ok.mean())))
        for j, comparator in enumerate(comparators):
            reference = correct[comparator][mask]
            lo, hi = np.percentile(estimates[:, j], [2.5, 97.5])
            row = dict(Subset=subset, Questions=int(mask.sum()), Videos=len(v),
                       Target='Plain-text', Comparator=comparator,
                       Delta_pp=100*float((target.astype(int)-reference.astype(int)).mean()),
                       CI95_low_pp=float(lo), CI95_high_pp=float(hi),
                       Wrong_to_correct=int((~reference & target).sum()),
                       Correct_to_wrong=int((reference & ~target).sum()),
                       Both_correct=int((reference & target).sum()),
                       Both_wrong=int((~reference & ~target).sum()),
                       Video_swap_p='', Holm_p='', Swap_method='', Swap_draws='',
                       Scope='additional_exploratory_overall' if number == 0 else 'exploratory_subset')
            if number == 0:
                value, method, draws = cluster_swap_pvalue(dvs[j], args.permutations, args.seed + 1000 + j)
                row.update(Video_swap_p=value, Swap_method=method, Swap_draws=draws)
            paired.append(row)
        print('Scored:', subset, flush=True)
    overall = [row for row in paired if row['Subset'] == 'Overall']
    for row, adjusted in zip(overall, holm_adjust([row['Video_swap_p'] for row in overall])):
        row['Holm_p'] = adjusted
        print(f"Plain-text minus {row['Comparator']}: {row['Delta_pp']:+.3f} pp; "
              f"95% CI [{row['CI95_low_pp']:+.3f}, {row['CI95_high_pp']:+.3f}]; "
              f"Holm p={adjusted:.5g}; W->C={row['Wrong_to_correct']}, C->W={row['Correct_to_wrong']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'accuracy_summary.csv', summary)
    write_csv(out / 'paired_summary.csv', paired)
    length_path = base / 's22_plaintext_comparison_v1/thg_plaintext_graph/representation_report_test_8564.json'
    lengths = json.loads(length_path.read_text())['lengths'] if length_path.is_file() else None
    protocol = dict(questions=len(ids), videos=1000, inference=False, media_access=False,
                    bootstrap_unit='video', accuracy_weighting='questions',
                    bootstrap_repetitions=args.bootstrap, permutations=args.permutations, seed=args.seed,
                    prediction_files={name: str(base / item[0]) for name, item in FILES.items()},
                    invalid_predictions=invalid, invalid_handling='Remain incorrect in denominator.',
                    holm_family=['Plain-text minus Matched Graph', 'Plain-text minus No Graph'],
                    multiplicity_scope='Two additional exploratory overall contrasts; separate from the previously reported S19 four-comparison family.',
                    ci_scope='Marginal percentile intervals, not simultaneous intervals.',
                    interpretation='Fixed saved predictions; no training-seed variability. Nonsignificance does not establish equivalence. Input token budgets are not matched.',
                    evidence_lengths=lengths)
    (out / 'statistics_protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2)+'\n')
    lines = ['# Additional plain-text paired statistics', '',
             'Video-cluster bootstrap; paired video-label swaps; two additional exploratory overall contrasts.', '',
             '| Contrast | Difference (pp) | Marginal 95% CI (pp) | Holm p | W to C | C to W |',
             '|---|---:|---|---:|---:|---:|']
    for r in overall:
        lines.append(f"| Plain-text minus {r['Comparator']} | {r['Delta_pp']:+.3f} | "
                     f"[{r['CI95_low_pp']:+.3f}, {r['CI95_high_pp']:+.3f}] | {r['Holm_p']:.5g} | "
                     f"{r['Wrong_to_correct']} | {r['Correct_to_wrong']} |")
    lines += ['', 'Not a test of equivalence or graph topology alone; token lengths differ. '
              'These results concern the S14/S15/S22 additional series, not the main-paper 89.54% series.']
    (out / 'paired_statistics.md').write_text('\n'.join(lines)+'\n')
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
