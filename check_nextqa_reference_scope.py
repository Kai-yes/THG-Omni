"""Compare Table VIII question-view IDs with saved full grounding tracks.

Reads only local JSON files. Does not load media/models, rename identities,
change graph inputs, or score QA predictions. Structural ID resolution is not
visual identity accuracy. The 50 sample IDs are frozen from the Table VIII export.
"""
import thg_paths as _thg

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

SAMPLE_IDS = [
    'NExTQA_test_03703', 'NExTQA_test_05688', 'NExTQA_test_03934', 'NExTQA_test_04699',
    'NExTQA_test_01765', 'NExTQA_test_07904', 'NExTQA_test_04558', 'NExTQA_test_04303',
    'NExTQA_test_02160', 'NExTQA_test_01194', 'NExTQA_test_03922', 'NExTQA_test_01832',
    'NExTQA_test_02723', 'NExTQA_test_03369', 'NExTQA_test_03038', 'NExTQA_test_02291',
    'NExTQA_test_00265', 'NExTQA_test_08337', 'NExTQA_test_08239', 'NExTQA_test_07819',
    'NExTQA_test_07508', 'NExTQA_test_05132', 'NExTQA_test_01324', 'NExTQA_test_02132',
    'NExTQA_test_03801', 'NExTQA_test_04680', 'NExTQA_test_08288', 'NExTQA_test_00232',
    'NExTQA_test_04253', 'NExTQA_test_03413', 'NExTQA_test_02404', 'NExTQA_test_07537',
    'NExTQA_test_00028', 'NExTQA_test_01501', 'NExTQA_test_06004', 'NExTQA_test_01826',
    'NExTQA_test_05634', 'NExTQA_test_05730', 'NExTQA_test_03355', 'NExTQA_test_06479',
    'NExTQA_test_05207', 'NExTQA_test_04313', 'NExTQA_test_01487', 'NExTQA_test_00881',
    'NExTQA_test_00956', 'NExTQA_test_01632', 'NExTQA_test_03843', 'NExTQA_test_07516',
    'NExTQA_test_01721', 'NExTQA_test_06206',
]


def read(path):
    data = path.read_bytes()
    return json.loads(data.decode('utf-8')), hashlib.sha256(data).hexdigest()


def has_geometry(track):
    for point in track.get('objects', []):
        if not isinstance(point, dict) or not isinstance(point.get('frame'), (int, float)):
            continue
        box = point.get('bbox')
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        if all(isinstance(x, (int, float)) and math.isfinite(x) for x in box):
            if box[0] < box[2] and box[1] < box[3]:
                return True
    return False


def inspect(sid, graph, grounding):
    if str(graph.get('sample_id')) != sid:
        raise ValueError(f'Graph sample ID mismatch: {sid}')
    tid = str(graph['grounding_task_id'])
    if grounding.get('task_id') is not None and str(grounding['task_id']) != tid:
        raise ValueError(f'Grounding task ID mismatch: {sid}')
    view_ids = {str(n['node_id']) for n in graph['scene_graph']['nodes']
                if n.get('node_type') == 'person'}
    tracks = defaultdict(list)
    for track in grounding.get('tracks', []):
        name = track.get('track_name')
        if name is not None:
            tracks[str(name)].append(track)
    full_usable = {name for name, values in tracks.items()
                   if len(values) == 1 and has_geometry(values[0])}
    duplicate_ids = {name for name, values in tracks.items() if len(values) > 1}
    refs, claim_count = [], 0
    for line in graph['structured_evidence_text'].splitlines():
        if not line.strip().startswith('{'):
            continue
        claim = json.loads(line)
        if not isinstance(claim, dict) or 'claim_type' not in claim:
            raise ValueError(f'Unknown semantic JSON schema in {sid}')
        evidence = claim['temporal_evidence']
        for role in ('node_id', 'subject_node_id', 'object_node_id'):
            if evidence.get(role) is None:
                continue
            ref = str(evidence[role])
            in_view, in_full = ref in view_ids, ref in full_usable
            status = ('direct_in_question_view' if in_view else
                      'absent_from_view_but_full_track_available' if in_full else
                      'unresolved_in_both')
            refs.append(dict(sample_id=sid, grounding_task_id=tid,
                             claim_index=claim_count, claim_type=claim['claim_type'],
                             reference_role=role, reference_id=ref,
                             in_question_view=in_view, name_in_full_cache=ref in tracks,
                             full_cache_id_ambiguous=ref in duplicate_ids,
                             unique_full_track_with_saved_geometry=in_full,
                             structural_status=status))
        claim_count += 1
    counts = Counter(r['structural_status'] for r in refs)
    row = dict(sample_id=sid, grounding_task_id=tid, video_path=grounding.get('video_path', ''),
               view_person_ids='|'.join(sorted(view_ids)),
               full_track_ids='|'.join(sorted(tracks)),
               unique_full_tracks_with_geometry='|'.join(sorted(full_usable)),
               ambiguous_full_ids='|'.join(sorted(duplicate_ids)),
               claims=claim_count, references=len(refs),
               direct_in_question_view=counts['direct_in_question_view'],
               recovered_from_full_cache=counts['absent_from_view_but_full_track_available'],
               unresolved_in_both=counts['unresolved_in_both'])
    return row, refs


def write_csv(path, rows):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path,
                   default=_thg.ROOT)
    p.add_argument('--graph-root', type=Path)
    p.add_argument('--grounding-root', type=Path)
    p.add_argument('--output-root', type=Path)
    args = p.parse_args()
    root = args.project_root
    graphs = args.graph_root or root/'outputs/nextqa/s06_predicted_graph_test_8564/graphs'
    cache = args.grounding_root or root/'outputs/nextqa/s03_scene_graph_test_8564/grounding'
    out = args.output_root or root/'outputs/nextqa/reference_scope_check_v1'
    if out.resolve() == graphs.resolve() or out.resolve() == cache.resolve():
        raise ValueError('Output must be a separate report folder')
    views, refs, missing = [], [], []
    for sid in SAMPLE_IDS:
        gp = graphs/(sid+'.json')
        if not gp.is_file():
            missing.append(str(gp))
            continue
        graph, gh = read(gp)
        tid = str(graph['grounding_task_id'])
        if not tid or Path(tid).name != tid:
            raise ValueError(f'Invalid grounding task ID: {sid}')
        fp = cache/(tid+'.json')
        if not fp.is_file():
            missing.append(str(fp))
            continue
        full, fh = read(fp)
        row, rr = inspect(sid, graph, full)
        row.update(graph_file=str(gp), graph_sha256=gh,
                   grounding_file=str(fp), grounding_sha256=fh)
        views.append(row)
        refs.extend(rr)
    if missing:
        print('Missing source JSON files:')
        for name in missing:
            print(name)
        raise SystemExit('Incomplete sources: no aggregate coverage was calculated or saved.')
    if len(views) != 50:
        raise RuntimeError('Expected exactly the original 50 graph views')
    counts = Counter(r['structural_status'] for r in refs)
    n = len(refs)
    direct = counts['direct_in_question_view']
    recovered = counts['absent_from_view_but_full_track_available']
    full_geometry = sum(r['unique_full_track_with_saved_geometry'] for r in refs)
    summary = dict(
        sampled_graph_views=len(views), claims=sum(r['claims'] for r in views),
        reference_occurrences=n, view_direct_references=direct,
        view_direct_coverage_percent=100*direct/n if n else None,
        full_cache_name_matched_references=sum(r['name_in_full_cache'] for r in refs),
        full_cache_unique_geometry_references=full_geometry,
        full_cache_unique_geometry_coverage_percent=100*full_geometry/n if n else None,
        additional_references_resolvable_in_full_cache=recovered,
        view_or_full_cache_resolvable_references=direct+recovered,
        view_or_full_cache_coverage_percent=100*(direct+recovered)/n if n else None,
        unresolved_in_both=counts['unresolved_in_both'],
        views_with_recovered_references=sum(r['recovered_from_full_cache'] > 0 for r in views),
        views_with_ambiguous_full_track_ids=sum(bool(r['ambiguous_full_ids']) for r in views),
        interpretation='Original question-view coverage and full-cache structural resolution are separate metrics. '
        'A full-cache resolution requires a unique same-name track with saved geometry. '
        'Neither metric establishes visual identity correctness. No ID alias was inferred, '
        'and no graph, media, QA output or human label was modified.')
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'view_scope_comparison.csv', views)
    if refs:
        write_csv(out/'reference_scope_details.csv', refs)
    temp = out/'summary.json.tmp'
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(out/'summary.json')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Reports:', out)


if __name__ == '__main__':
    main()
