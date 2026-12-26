"""Screen cross-ID trajectory correspondences in the frozen Table VIII sample.

Run after check_nextqa_reference_scope.py. Standard library only; JSON/CSV input,
no video access, CUDA, models, graph rewriting, or automatic identity relabeling.
Overlap screening is NOT semantic identity accuracy or proof of model usage.
"""
import thg_paths as _thg

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def load_json(path):
    raw = path.read_bytes()
    return json.loads(raw.decode('utf-8')), hashlib.sha256(raw).hexdigest()


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def boxes(points):
    result = {}
    for point in points:
        frame, box = point.get('frame'), point.get('bbox')
        if (isinstance(frame, bool) or not isinstance(frame, (int, float))
                or not math.isfinite(frame) or frame < 0 or int(frame) != frame):
            raise ValueError('Invalid stored frame index')
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError('Invalid stored bounding box')
        frame = int(frame)
        if frame in result:
            raise ValueError(f'Duplicate frame in one trajectory: {frame}')
        result[frame] = list(box)
    return result


def iou(a, b):
    inter = (max(0, min(a[2], b[2]) - max(a[0], b[0]))
             * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    union = ((a[2]-a[0])*(a[3]-a[1])
             + (b[2]-b[0])*(b[3]-b[1]) - inter)
    return inter / union if union else 0.0


def compare(source, target, args):
    common = sorted(source.keys() & target.keys())
    scores = [iou(source[f], target[f]) for f in common]
    mean = sum(scores)/len(scores) if scores else None
    fraction = sum(x >= args.iou_threshold for x in scores)/len(scores) if scores else None
    smaller_coverage = len(common)/min(len(source), len(target)) if source and target else 0.0
    eligible = len(common) >= args.min_common_frames and smaller_coverage >= args.min_smaller_coverage
    high = bool(eligible and mean >= args.iou_threshold
                and fraction >= args.min_high_iou_fraction)
    return dict(source_frames=len(source), target_frames=len(target),
                common_frames=len(common), mean_box_iou=mean,
                common_fraction_of_source=len(common)/len(source) if source else 0.0,
                common_fraction_of_target=len(common)/len(target) if target else 0.0,
                common_fraction_of_shorter_track=smaller_coverage,
                fraction_common_frames_above_iou_threshold=fraction,
                sufficient_shared_frames=eligible, high_overlap_candidate=high,
                common_frame_indices=json.dumps(common),
                per_frame_box_ious=json.dumps([round(x, 6) for x in scores]))


def screen(source_tracks, view_nodes, args):
    if len(source_tracks) != 1:
        return ('no_same_name_cache_track' if not source_tracks else 'ambiguous_cache_track_id'), [], None
    source = boxes(source_tracks[0].get('objects', []))
    if not source:
        return 'cache_track_without_geometry', [], None
    pairs = []
    for node in view_nodes:
        metrics = compare(source, boxes(node.get('trajectory', [])), args)
        pairs.append(dict(candidate_view_id=str(node['node_id']), **metrics))
    pairs.sort(key=lambda x: (x['sufficient_shared_frames'],
                             x['mean_box_iou'] if x['mean_box_iou'] is not None else -1,
                             x['common_frames']), reverse=True)
    if not pairs:
        return 'no_view_person_nodes', pairs, None
    eligible = [x for x in pairs if x['sufficient_shared_frames']]
    high = [x for x in eligible if x['high_overlap_candidate']]
    if not any(x['common_frames'] for x in pairs):
        status = 'no_common_frames'
    elif not eligible:
        status = 'insufficient_shared_frames'
    elif not high:
        status = 'no_high_overlap_candidate'
    elif len(high) > 1:
        status = 'multiple_high_overlap_candidates'
    else:
        others = [x for x in eligible if x is not high[0]]
        margin = high[0]['mean_box_iou'] - max(x['mean_box_iou'] for x in others) if others else None
        high[0]['eligible_runner_up_iou_margin'] = margin
        status = ('distinct_high_overlap_candidate' if margin is None or margin >= args.min_margin
                  else 'high_overlap_with_small_margin')
    best = high[0] if len(high) == 1 else pairs[0]
    return status, pairs, best


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path,
                   default=_thg.ROOT)
    p.add_argument('--scope-root', type=Path)
    p.add_argument('--output-root', type=Path)
    p.add_argument('--iou-threshold', type=float, default=0.8)
    p.add_argument('--min-common-frames', type=int, default=3)
    p.add_argument('--min-smaller-coverage', type=float, default=0.8)
    p.add_argument('--min-high-iou-fraction', type=float, default=0.8)
    p.add_argument('--min-margin', type=float, default=0.15)
    args = p.parse_args()
    for value in (args.iou_threshold, args.min_smaller_coverage,
                  args.min_high_iou_fraction, args.min_margin):
        if not 0 <= value <= 1:
            raise ValueError('Screening fractions must lie in [0, 1]')
    if args.min_common_frames < 1:
        raise ValueError('At least one common frame is required')
    base = args.project_root/'outputs/nextqa'
    scope = args.scope_root or base/'reference_scope_check_v1'
    out = args.output_root or base/'cross_id_track_check_v1'
    views = load_csv(scope/'view_scope_comparison.csv')
    refs = load_csv(scope/'reference_scope_details.csv')
    if len(views) != 50 or len({v['sample_id'] for v in views}) != 50 or len(refs) != 464:
        raise ValueError('Expected the original 50-view / 464-reference report')
    if out.resolve() == scope.resolve():
        raise ValueError('Use a separate output directory')
    grouped = defaultdict(list)
    for r in refs:
        grouped[r['sample_id']].append(r)
    if set(grouped) - {v['sample_id'] for v in views}:
        raise ValueError('Reference sample not present in view inventory')
    review, all_pairs, reference_results = [], [], []
    for v in views:
        sid = v['sample_id']
        graph, gh = load_json(Path(v['graph_file']))
        full, fh = load_json(Path(v['grounding_file']))
        if gh != v['graph_sha256'] or fh != v['grounding_sha256']:
            raise ValueError(f'Source changed since scope comparison: {sid}')
        if graph.get('sample_id') != sid or str(graph['grounding_task_id']) != v['grounding_task_id']:
            raise ValueError(f'Source sample/task mismatch: {sid}')
        if full.get('task_id') is not None and str(full['task_id']) != v['grounding_task_id']:
            raise ValueError(f'Cache task mismatch: {sid}')
        nodes = [n for n in graph['scene_graph']['nodes'] if n.get('node_type') == 'person']
        node_ids = [str(n['node_id']) for n in nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError(f'Duplicate question-view person IDs: {sid}')
        tracks = defaultdict(list)
        for t in full.get('tracks', []):
            if t.get('track_name') is not None:
                tracks[str(t['track_name'])].append(t)
        claims = [json.loads(line) for line in graph['structured_evidence_text'].splitlines()
                  if line.strip().startswith('{')]
        records = grouped.get(sid, [])
        non_direct = defaultdict(list)
        for r in records:
            direct = r['reference_id'] in node_ids
            if direct != (r['in_question_view'] == 'True'):
                raise ValueError(f'Previous direct-ID status mismatch: {sid}')
            if direct:
                reference_results.append(dict(r, cross_id_screen_status='same_id_in_view_not_cross_id_tested'))
            else:
                non_direct[r['reference_id']].append(r)
        for ref_id, occurrences in sorted(non_direct.items()):
            status, pairs, top = screen(tracks.get(ref_id, []), nodes, args)
            descriptions = [dict(claim_index=int(r['claim_index']),
                                 reference_role=r['reference_role'],
                                 claim=claims[int(r['claim_index'])]) for r in occurrences]
            row = dict(sample_id=sid, reference_id=ref_id,
                       reference_occurrences=len(occurrences), screen_status=status,
                       candidate_view_id=top['candidate_view_id'] if top else '',
                       video_path=full.get('video_path', ''), view_person_ids='|'.join(node_ids),
                       full_cache_ids='|'.join(sorted(tracks)),
                       semantic_claims_json=json.dumps(descriptions, ensure_ascii=False),
                       human_decision='', human_mapped_view_id='', human_notes='')
            if top:
                row.update(top)
            review.append(row)
            all_pairs.extend(dict(sample_id=sid, reference_id=ref_id, **pair) for pair in pairs)
            reference_results.extend(dict(r, cross_id_screen_status=status,
                                          candidate_view_id=row['candidate_view_id']) for r in occurrences)
    if len(reference_results) != 464:
        raise ValueError('Reference count changed during screening')
    participant_counts = Counter(r['screen_status'] for r in review)
    occurrence_counts = Counter()
    for r in review:
        occurrence_counts[r['screen_status']] += r['reference_occurrences']
    high = [r for r in review if r['screen_status'] == 'distinct_high_overlap_candidate']
    summary = dict(
        version='cross_id_geometry_screen_v1', sampled_graph_views=50,
        total_reference_occurrences=464,
        same_id_in_view_references=sum(r['in_question_view'] == 'True' for r in refs),
        cross_id_test_population_reference_occurrences=sum(r['reference_occurrences'] for r in review),
        cross_id_test_population_unique_video_reference_pairs=len(review),
        status_by_reference_occurrence=dict(sorted(occurrence_counts.items())),
        status_by_unique_video_reference_pair=dict(sorted(participant_counts.items())),
        distinct_high_overlap_candidate_reference_occurrences=sum(r['reference_occurrences'] for r in high),
        distinct_high_overlap_candidate_unique_video_reference_pairs=len(high),
        distinct_high_overlap_candidate_videos=len({r['sample_id'] for r in high}),
        distinct_high_overlap_candidates_with_partial_source_frame_coverage=sum(
            r['common_fraction_of_source'] < 1 for r in high),
        screening_rules=dict(mean_iou_at_least=args.iou_threshold,
                             common_frames_at_least=args.min_common_frames,
                             common_fraction_of_shorter_track_at_least=args.min_smaller_coverage,
                             fraction_common_frames_at_iou_threshold_at_least=args.min_high_iou_fraction,
                             margin_over_other_eligible_candidate_at_least=args.min_margin),
        interpretation='Heuristic screening of cached-track versus question-view geometry only. '
        'Thresholds prioritize review; they are not validated identity-accuracy criteria. '
        'A same-name cache track is only an anchor for comparison, not verified semantic identity. '
        'A distinct high-overlap candidate is not a human-confirmed binding or proof of model usage. '
        'Different semantic IDs may share a candidate; no one-to-one mapping is assumed. '
        'No graph, media, QA prediction, or human label was modified.')
    protected = {scope.resolve()}
    protected.update(Path(v[k]).parent.resolve() for v in views for k in ('graph_file', 'grounding_file'))
    if out.resolve() in protected:
        raise ValueError('Output must be separate from source directories')
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'participant_candidates.csv', review)
    write_csv(out/'trajectory_pair_comparisons.csv', all_pairs)
    write_csv(out/'reference_screening.csv', reference_results)
    # Keep all candidates in the review sheet, including high-overlap cases.
    write_csv(out/'manual_review_queue.csv', sorted(review, key=lambda r: (
        r['screen_status'] == 'distinct_high_overlap_candidate', -r['reference_occurrences'],
        r['sample_id'], r['reference_id'])))
    temp = out/'summary.json.tmp'
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(out/'summary.json')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('\n03703 cross-ID candidates:')
    for r in review:
        if r['sample_id'] == 'NExTQA_test_03703':
            print(json.dumps({k: r.get(k) for k in (
                'reference_id', 'screen_status', 'candidate_view_id', 'source_frames',
                'target_frames', 'common_frames', 'mean_box_iou',
                'common_fraction_of_source', 'common_fraction_of_target')}, ensure_ascii=False))
    print('\nReports:', out)


if __name__ == '__main__':
    main()
