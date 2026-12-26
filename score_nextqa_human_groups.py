#!/usr/bin/env python3
"""CPU scoring of frozen, overlapping, question-text groups. No model inference."""
import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

GROUPS = {
    'person_identification': '人物识别',
    'human_action': '人物行为',
    'temporal_reasoning': '时间推理',
    'human_interaction': '人物交互',
    'general_non_human': '非人物中心通用问题',
    'other_human': '其他人物问题',
}
FILES = {
    'No Graph': 's15_graph_controls_v1/thg_no_graph/nextqa_thg_no_graph_test_8564.json',
    'Shuffled Graph': 's15_graph_controls_v1/thg_shuffled_graph/nextqa_thg_shuffled_graph_test_8564.json',
    'Matched Graph': 's14_identity_temporal_ablation_v1/thg_matched_graph/nextqa_thg_matched_graph_test_8564.json',
}
ABLATIONS = {
    'w/o Identity': 's14_identity_temporal_ablation_v1/thg_wo_identity/nextqa_thg_wo_identity_test_8564.json',
    'w/o Temporal': 's14_identity_temporal_ablation_v1/thg_wo_temporal/nextqa_thg_wo_temporal_test_8564.json',
}

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--labels', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--include-ablations', action='store_true')
    p.add_argument('--labels-only', action='store_true')
    p.add_argument('--assistant-reviewed-only', action='store_true', help='Exploratory subset; not equivalent to human validation.')
    args = p.parse_args()
    root = args.project_root.resolve()
    base = root / 'outputs/nextqa'
    labels_path = args.labels or root / 'metadata/nextqa_groups.csv'
    out = args.output_dir or base / 's16_human_group_analysis_v1'
    with labels_path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row['sample_id']: row for row in rows}
    if len(rows) != 8564 or len(indexed) != 8564:
        raise ValueError('Labels must contain all 8564 unique question IDs')
    allowed = set(GROUPS) | {'uncertain'}
    assignments = {}
    for sid, row in indexed.items():
        labels = set(filter(None, row['reviewed_labels'].split(';')))
        if not labels or labels - allowed:
            raise ValueError(f'Invalid labels at {sid}: {labels}')
        assignments[sid] = labels
    eligible = [sid for sid in indexed if 'uncertain' not in assignments[sid]
                and (not args.assistant_reviewed_only or indexed[sid]['review_status'] == 'assistant_reviewed')]
    members = {'all_resolved_questions': eligible}
    members.update({name: [sid for sid in eligible if name in assignments[sid]] for name in GROUPS})
    metadata = dict(num_questions=8564, label_sha256=sha256(labels_path),
                    eligible_questions=len(eligible), uncertain_questions=sum('uncertain' in x for x in assignments.values()),
                    review_status_counts=dict(Counter(row['review_status'] for row in rows)),
                    group_counts={group: len(ids) for group, ids in members.items()},
                    assistant_reviewed_only=args.assistant_reviewed_only,
                    annotation_status='Provisional assistant-assisted question-text labels; no human agreement or video-grounded validation claimed.',
                    grouping='Multi-label; overlapping group counts must not be summed. Uncertain rows excluded from all scored groups.')
    out.mkdir(parents=True, exist_ok=True)
    if args.labels_only:
        (out / 'group_counts.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return
    paths = {name: base / rel for name, rel in {**FILES, **(ABLATIONS if args.include_ablations else {})}.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise SystemExit('Wait for these full predictions before scoring:\n' + '\n'.join(missing))
    spec = importlib.util.spec_from_file_location('nextqa_groups_s02', root / 'scripts/nextqa/S02_score_nextqa.py')
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    def index(path):
        values = scorer.load_rows(path)
        result = {scorer.sample_id(row): row for row in values}
        if len(values) != 8564 or len(result) != 8564 or result.keys() != indexed.keys():
            raise ValueError(f'Expected exactly the frozen 8564 IDs: {path}')
        return result
    manifest = index(base / 's00_frozen_manifest/nextqa_test_8564.json')
    reference = index(base / 's00_frozen_manifest/nextqa_test_8564_answers.json')
    for sid, row in indexed.items():
        question = str(manifest[sid]['question']).strip()
        if 'question_sha256' in row:
            valid = hashlib.sha256(question.encode('utf-8')).hexdigest() == row['question_sha256']
        else:
            valid = row['question'].strip() == question
        if not valid:
            raise ValueError(f'Label/question mismatch at {sid}')
    gold = {sid: scorer.normalize_gold(row) for sid, row in reference.items()}
    correct = {}
    invalid = {}
    for name, path in paths.items():
        predictions = index(path)
        normalized = {sid: scorer.normalize_prediction(row.get('prediction')) for sid, row in predictions.items()}
        correct[name] = {sid: value == gold[sid] for sid, value in normalized.items()}
        invalid[name] = {sid for sid, value in normalized.items() if value is None}
    table = []
    detail = []
    paired = []
    for group, ids in members.items():
        row = dict(Group=group, Group_Chinese=GROUPS.get(group, '所有可分组问题'), Count=len(ids),
                   Videos=len({str(manifest[sid]['video_id']) for sid in ids}))
        for condition in paths:
            hits = sum(correct[condition][sid] for sid in ids)
            row[condition] = 100 * hits / len(ids) if ids else None
            detail.append(dict(Group=group, Condition=condition, Count=len(ids), Correct=hits,
                               Invalid=sum(sid in invalid[condition] for sid in ids), Accuracy_percent=row[condition]))
        for condition in paths:
            if condition == 'Matched Graph':
                continue
            improved = sum(not correct[condition][sid] and correct['Matched Graph'][sid] for sid in ids)
            regressed = sum(correct[condition][sid] and not correct['Matched Graph'][sid] for sid in ids)
            delta = 100 * (improved - regressed) / len(ids) if ids else None
            row['Matched_minus_' + condition + '_pp'] = delta
            paired.append(dict(Group=group, Comparator=condition, Count=len(ids),
                               Matched_minus_comparator_pp=delta, Wrong_to_correct=improved, Correct_to_wrong=regressed))
        table.append(row)
        shown = ' '.join(f'{row[name]:.2f}' if row[name] is not None else 'NA' for name in paths)
        print(f'{group:26s} n={len(ids):4d} videos={row["Videos"]:3d} | {shown}')
    for name, values in [('human_groups_summary.csv', table), ('human_groups_details.csv', detail), ('human_groups_paired.csv', paired)]:
        with (out / name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    metadata.update(prediction_files={name: str(path) for name, path in paths.items()},
                    invalid_predictions={name: len(values) for name, values in invalid.items()},
                    summary=table, paired_differences=paired,
                    note='Accuracy is conditional on the text grouping. Temporal QA accuracy does not measure timestamp/interval grounding accuracy. No significance claim is made.')
    (out / 'human_groups_metrics.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Columns:', ', '.join(paths))
    print('Saved:', out)

if __name__ == '__main__':
    main()
