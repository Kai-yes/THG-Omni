#!/usr/bin/env python3
"""Paired analysis of saved NExT-QA predictions. Reads no video/audio/model files."""
import argparse
import csv
import importlib.util
import json
import zipfile
from pathlib import Path
import numpy as np

FILES = {
    'No Graph': 's15_graph_controls_v1/thg_no_graph/nextqa_thg_no_graph_test_8564.json',
    'Shuffled Graph': 's15_graph_controls_v1/thg_shuffled_graph/nextqa_thg_shuffled_graph_test_8564.json',
    'Matched Graph': 's14_identity_temporal_ablation_v1/thg_matched_graph/nextqa_thg_matched_graph_test_8564.json',
}
ABLATIONS = {
    'w/o Identity': 's14_identity_temporal_ablation_v1/thg_wo_identity/nextqa_thg_wo_identity_test_8564.json',
    'w/o Temporal': 's14_identity_temporal_ablation_v1/thg_wo_temporal/nextqa_thg_wo_temporal_test_8564.json',
}
GROUPS = ['person_identification', 'human_action', 'temporal_reasoning',
          'human_interaction', 'general_non_human', 'other_human']


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cluster_resamples(n_video, delta_video, repetitions, seed):
    """Sample videos uniformly; keep all questions and their paired scores.

    delta_video has shape (comparisons, videos). Each replicate is a ratio
    of total question-score differences to total questions in sampled videos.
    """
    rng = np.random.default_rng(seed)
    estimates = np.empty((repetitions, len(delta_video)), dtype=np.float64)
    nv = len(n_video)
    for start in range(0, repetitions, 256):
        stop = min(start + 256, repetitions)
        index = rng.integers(0, nv, size=(stop - start, nv))
        denominator = n_video[index].sum(axis=1)
        for j, dv in enumerate(delta_video):
            estimates[start:stop, j] = 100 * dv[index].sum(axis=1) / denominator
    return estimates


def cluster_swap_pvalue(delta_video, repetitions, seed):
    """Two-sided paired label swaps at video level, under exchangeability.

    Flip the sign of all score differences in a video together. Nonzero
    video sums alone affect this statistic. Enumerate when <=16 contribute.
    """
    delta = np.asarray(delta_video, dtype=np.int64)
    delta = delta[delta != 0]
    if not len(delta):
        return 1.0, 'exact_video_label_swap', 1
    observed = abs(int(delta.sum()))
    if len(delta) <= 16:
        total = 1 << len(delta)
        extreme = 0
        for start in range(0, total, 256):
            numbers = np.arange(start, min(start + 256, total), dtype=np.uint64)
            bits = (numbers[:, None] >> np.arange(len(delta), dtype=np.uint64)) & 1
            signs = 2 * bits.astype(np.int8) - 1
            extreme += int((np.abs(signs @ delta) >= observed).sum())
        return extreme / total, 'exact_video_label_swap', total
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, repetitions, 256):
        size = min(256, repetitions - start)
        signs = 2 * rng.integers(0, 2, size=(size, len(delta)), dtype=np.int8) - 1
        extreme += int((np.abs(signs @ delta) >= observed).sum())
    return (extreme + 1) / (repetitions + 1), 'monte_carlo_video_label_swap', repetitions


def holm_adjust(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind='stable')
    result = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        result[index] = min(1.0, running)
    return result.tolist()


def score_subset(name, mask, video_ids, correct, conditions, bootstrap, permutations, seed):
    ids = np.flatnonzero(mask)
    comparators = [c for c in conditions if c != 'Matched Graph']
    videos, inverse = np.unique(video_ids[ids], return_inverse=True)
    n_video = np.bincount(inverse)
    sums = {c: np.bincount(inverse, weights=correct[c][ids], minlength=len(videos)).astype(np.int64)
            for c in conditions}
    dv = np.array([sums['Matched Graph'] - sums[c] for c in comparators], dtype=np.int64)
    estimates = cluster_resamples(n_video, dv, bootstrap, seed)
    rows = []
    for j, comparator in enumerate(comparators):
        a = correct[comparator][ids]
        b = correct['Matched Graph'][ids]
        lo, hi = np.percentile(estimates[:, j], [2.5, 97.5])
        row = dict(Subset=name, Questions=len(ids), Videos=len(videos), Comparator=comparator,
                   Comparator_accuracy_percent=100 * float(a.mean()),
                   Matched_accuracy_percent=100 * float(b.mean()),
                   Matched_minus_comparator_pp=100 * float((b.astype(int) - a.astype(int)).mean()),
                   CI95_low_pp=float(lo), CI95_high_pp=float(hi),
                   Wrong_to_correct=int((~a & b).sum()), Correct_to_wrong=int((a & ~b).sum()),
                   Both_correct=int((a & b).sum()), Both_wrong=int((~a & ~b).sum()),
                   Video_swap_p='', Video_swap_p_holm='', Permutation_method='', Permutation_draws='',
                   Interpretation_scope='overall' if name == 'Overall' else 'exploratory_subset')
        if name == 'Overall':
            p, method, draws = cluster_swap_pvalue(dv[j], permutations, seed + 1000 + j)
            row.update(Video_swap_p=p, Permutation_method=method, Permutation_draws=draws)
        rows.append(row)
    if name == 'Overall':
        for row, adjusted in zip(rows, holm_adjust([r['Video_swap_p'] for r in rows])):
            row['Video_swap_p_holm'] = adjusted
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--include-ablations', action='store_true')
    parser.add_argument('--include-groups', action='store_true')
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--permutations', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261121)
    args = parser.parse_args()
    if args.bootstrap < 100 or args.permutations < 100:
        raise ValueError('Use at least 100 resamples; default 10000 for reporting.')
    root = args.project_root.resolve()
    base = root / 'outputs/nextqa'
    out = args.output_dir or base / 's19_paired_statistics_v1'
    spec = importlib.util.spec_from_file_location('nextqa_paired_s02', root / 'scripts/nextqa/S02_score_nextqa.py')
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    def index(path):
        rows = scorer.load_rows(path)
        result = {scorer.sample_id(row): row for row in rows}
        if len(rows) != len(result):
            raise ValueError(f'Duplicate question IDs: {path}')
        return result
    # Only local JSON/CSV paths are opened. Video path strings are never resolved.
    manifest_path = base / 's00_frozen_manifest/nextqa_test_8564.json'
    answer_path = base / 's00_frozen_manifest/nextqa_test_8564_answers.json'
    manifest, answer = index(manifest_path), index(answer_path)
    if len(manifest) != 8564 or manifest.keys() != answer.keys():
        raise ValueError('Expected the same frozen 8564 manifest/answer IDs.')
    ids = sorted(manifest)
    video_ids = np.array([str(manifest[sid]['video_id']) for sid in ids])
    gold = {sid: scorer.normalize_gold(answer[sid]) for sid in ids}
    relpaths = {**FILES, **(ABLATIONS if args.include_ablations else {})}
    conditions = list(relpaths)
    correct, invalid = {}, {}
    for name, relative in relpaths.items():
        pred = index(base / relative)
        if pred.keys() != manifest.keys():
            raise ValueError(f'Frozen question IDs do not match: {name}')
        values = [scorer.normalize_prediction(pred[sid].get('prediction')) for sid in ids]
        correct[name] = np.array([value == gold[sid] for sid, value in zip(ids, values)], dtype=bool)
        invalid[name] = sum(value is None for value in values)
        print(f'{name:18s} {int(correct[name].sum())}/8564 = {100*correct[name].mean():.4f}% | invalid={invalid[name]}', flush=True)
    types = np.array([str(manifest[sid].get('question_type') or answer[sid].get('question_type') or '') for sid in ids])
    valid_types = {'CH','CW','TC','TN','TP','DC','DL','DO'}
    if set(types) - valid_types:
        raise ValueError(f'Unknown/missing question types: {set(types)-valid_types}')
    subsets = [('Overall', np.ones(len(ids), dtype=bool))]
    subsets += [(name, np.isin(types, members)) for name, members in [
        ('Causal', ['CH','CW']), ('Temporal', ['TC','TN','TP']), ('Descriptive', ['DC','DL','DO'])]]
    subsets += [(t, types == t) for t in ['CH','CW','TC','TN','TP','DC','DL','DO']]
    grouping = {}
    group_subsets = []
    if args.include_groups:
        label_path = args.labels or base / 's15_graph_controls_v1/qa_groups_review.csv'
        with label_path.open(encoding='utf-8-sig', newline='') as f:
            label_rows = list(csv.DictReader(f))
        labels = {r['sample_id']: r for r in label_rows}
        if len(label_rows) != len(labels) or labels.keys() != manifest.keys():
            raise ValueError('Group CSV must cover the same frozen question IDs.')
        assigned = [set(filter(None, labels[sid]['reviewed_labels'].split(';'))) for sid in ids]
        allowed = set(GROUPS) | {'uncertain'}
        if any(not a or a - allowed for a in assigned):
            raise ValueError('Invalid question group labels.')
        resolved = np.array(['uncertain' not in a for a in assigned])
        group_subsets = [('all_resolved_questions', resolved)]
        group_subsets += [(g, resolved & np.array([g in a for a in assigned])) for g in GROUPS]
        grouping = dict(labels_path=str(label_path), uncertain_questions=int((~resolved).sum()),
                        annotation_status='Provisional assistant-assisted question-text labels; not human gold.',
                        overlapping_groups=True)
    out.mkdir(parents=True, exist_ok=True)
    benchmark_rows, group_rows = [], []
    for number, (name, mask) in enumerate(subsets + group_subsets):
        if not mask.any():
            print('EMPTY SUBSET:', name, flush=True)
            continue
        rows = score_subset(name, mask, video_ids, correct, conditions, args.bootstrap,
                            args.permutations, args.seed + number)
        (group_rows if number >= len(subsets) else benchmark_rows).extend(rows)
        if name == 'Overall':
            for r in rows:
                print(f"Matched - {r['Comparator']}: {r['Matched_minus_comparator_pp']:+.3f} pp | video bootstrap 95% CI [{r['CI95_low_pp']:+.3f}, {r['CI95_high_pp']:+.3f}] | Holm p={r['Video_swap_p_holm']:.4g}", flush=True)
        else:
            print(f"Scored {name}: {int(mask.sum())} questions", flush=True)
    write_csv(out / 'paired_summary.csv', benchmark_rows)
    if group_rows:
        write_csv(out / 'human_groups_paired_ci.csv', group_rows)
    videos, inverse = np.unique(video_ids, return_inverse=True)
    count_rows = [dict(video_id=v, Questions=int((inverse==i).sum()),
                       **{c+'_correct':int(correct[c][inverse==i].sum()) for c in conditions}) for i,v in enumerate(videos)]
    write_csv(out / 'paired_video_counts.csv', count_rows)
    metadata = dict(schema_version='nextqa_video_cluster_paired_statistics_v1',
                    questions=len(ids), videos=len(videos), model_inference=False, media_access=False,
                    prediction_files={n:str(base/p) for n,p in relpaths.items()},
                    invalid_predictions=invalid, invalid_handling='Counted as wrong; retained in denominator.',
                    bootstrap_unit='video', bootstrap_estimator='question-weighted paired accuracy difference',
                    bootstrap_repetitions=args.bootstrap, permutation_repetitions=args.permutations,
                    seed=args.seed, grouping=grouping,
                    overall_holm_family=[r['Comparator'] for r in benchmark_rows if r['Subset']=='Overall'],
                    ci_note='Marginal percentile 95% intervals; not simultaneous intervals. Subgroups are exploratory.',
                    permutation_note='Paired condition-label swaps within each video under an exchangeability null; Holm correction across all requested overall comparisons only.',
                    evidence_quality='This scores QA predictions. It does not measure identity binding, semantic support or timestamp accuracy.')
    (out / 'statistics_protocol.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# NExT-QA paired statistics','',
           'Videos are sampled with replacement as clusters. All questions from a sampled video remain paired; accuracy remains weighted by questions. Invalid predictions remain incorrect.','',
           '| Comparator | Matched − comparator (pp) | Video bootstrap 95% CI (pp) | Holm-adjusted video-swap p | W→C | C→W |',
           '|---|---:|---|---:|---:|---:|']
    for r in benchmark_rows:
        if r['Subset']=='Overall':
            lines.append(f"| {r['Comparator']} | {r['Matched_minus_comparator_pp']:+.3f} | [{r['CI95_low_pp']:+.3f}, {r['CI95_high_pp']:+.3f}] | {r['Video_swap_p_holm']:.5g} | {r['Wrong_to_correct']} | {r['Correct_to_wrong']} |")
    lines += ['', 'CIs are marginal, not simultaneous. Overall p-values are corrected across all requested overall comparisons. Group and question-type analyses are exploratory; overlapping groups are not independent and their counts must not be added. Provisional group labels are not human ground truth.', '',
              'These statistics quantify QA differences for fixed saved predictions and this test distribution. They do not measure training-seed variability or prove the identity/temporal graph components are necessary. A CI overlapping zero does not prove equivalence.']
    (out/'stats_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    archive = out/'paired_statistics_results.zip'
    payload = ['paired_summary.csv','paired_video_counts.csv','statistics_protocol.json','stats_report.md']
    if group_rows:
        payload.append('human_groups_paired_ci.csv')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in payload:
            z.write(out/name,name)
    print('Saved:', archive, flush=True)


if __name__ == '__main__':
    main()
