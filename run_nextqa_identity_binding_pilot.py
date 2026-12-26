"""Four-video post-hoc identity-binding pilot; existing semantic claims stay fixed.

Default: CPU preparation only. --run uses the SAME Qwen3-VL class/media route
as the supplied S05, in a separate output folder. Inputs are source video,
unfiltered native candidate masks, and existing predicted semantic references.
Manual review labels/indices, benchmark questions/options/answers, and QA
scores are never loaded. A valid JSON contract is not visual correctness.

Model inference has not been tested on the user's GPU by the authoring agent.
"""
from __future__ import annotations
import thg_paths as _thg

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

CASES = ['NExTQA_test_03703', 'NExTQA_test_01721', 'NExTQA_test_03369', 'NExTQA_test_03801']
REGION_TYPES = {'person', 'person_fragment', 'reflection', 'non_person', 'uncertain_or_mixed'}
RELATIONS = {'person': 'direct_person', 'person_fragment': 'part_of_person', 'reflection': 'reflection_of_person'}
SYSTEM = '''Resolve physical participants using the original video and track-labelled evidence cards.
All native tracks are unverified REGION proposals. A stable ID or large box does not prove a human.
Inspect the highlighted mask, not just the box. Classify every track, including objects, clothing,
isolated parts, reflections and mixed/drifting regions. Highlight colour is artificial; use original
video for clothing colour. Preserve uncertainty rather than force a positive decision.
Then associate the supplied semantic reference IDs with physical participants. Clothing changes,
posture changes, body parts or tracklet fragmentation must not automatically create new people.
Multiple semantic aliases and region tracks MAY refer to one participant when visible evidence is clear.
A reflection is an observation of a participant, not automatically an extra physical person.
If a track drifts between subjects or objects, mark uncertain_or_mixed; do not assign the whole track.
Use only evidence frames listed on the cards for track links. Links express evidence at those frames,
not verified identity for the entire trajectory. Untracked visible people may be semantic_only.
Do not invent track IDs. Do not alter semantic descriptions or their time intervals, and do not answer QA.
Return one complete JSON object, no markdown. Your output is a proposed correspondence, not ground truth.'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value, immutable=False):
    if immutable and path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError('Prepared input differs; choose a new --output-root: '+str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)


def source_claims(graph):
    claims, references = [], {}
    for line in graph['structured_evidence_text'].splitlines():
        if not line.strip().startswith('{'):
            continue
        claim = json.loads(line)
        evidence = claim['temporal_evidence']
        if 'claim_type' not in claim:
            raise ValueError('Unknown source semantic schema')
        claims.append(claim)
        for role in ('node_id', 'subject_node_id', 'object_node_id'):
            sid = evidence.get(role)
            if sid is not None:
                references.setdefault(str(sid), []).append(dict(
                    claim_type=claim['claim_type'], reference_role=role,
                    description=evidence.get('free_description', '')))
    return claims, references


def schema():
    return dict(
        track_assessments=[dict(track_id='one supplied native_N ID',
                                region_type='person | person_fragment | reflection | non_person | uncertain_or_mixed',
                                evidence_frame_indices=['one to three listed card frame integers'], reason='visible basis')],
        people=[dict(person_id='person_1 (unique neutral canonical ID)', visual_description='brief visible appearance',
                     semantic_aliases=['zero or more supplied semantic IDs'],
                     geometry_status='grounded | semantic_only',
                     video_evidence_frame_indices=['one to three original video frame integers'],
                     track_links=[dict(track_id='supplied native_N ID',
                                       relation='direct_person | part_of_person | reflection_of_person',
                                       evidence_frame_indices=['one to three listed frames of that track'])])],
        unresolved_semantic_references=[dict(semantic_id='supplied semantic ID not assigned to a person', reason='why unresolved')],
        limitations=['remaining uncertainty'])


def frames_valid(value, allowed):
    return (isinstance(value, list) and 1 <= len(value) <= 3
            and all(type(f) is int and f in allowed for f in value)
            and len(value) == len(set(value)))


def validate(output, packet):
    """External-reference/consistency checks only; does not judge image content."""
    if not isinstance(output, dict):
        return ['root_not_object'], []
    errors, warnings = [], []
    tracks = {t['track_id']: set(t['card_frame_indices']) for t in packet['candidate_tracks']}
    targets = set(packet['semantic_references'])
    nframes = packet['video_meta']['total_frames']
    assessments = output.get('track_assessments')
    if not isinstance(assessments, list):
        return ['track_assessments_not_list'], []
    region_map = {}
    for i, a in enumerate(assessments):
        if not isinstance(a, dict):
            errors.append(f'assessment_{i}_not_object'); continue
        tid = a.get('track_id')
        if not isinstance(tid, str) or tid not in tracks:
            errors.append(f'assessment_{i}_unknown_track'); continue
        if tid in region_map:
            errors.append('duplicate_track_assessment:'+tid)
        kind = a.get('region_type')
        region_map[tid] = kind if isinstance(kind, str) else None
        if not isinstance(kind, str) or kind not in REGION_TYPES:
            errors.append('invalid_region_type:'+tid)
        if not frames_valid(a.get('evidence_frame_indices'), tracks[tid]):
            errors.append('invalid_assessment_frames:'+tid)
        if not isinstance(a.get('reason'), str) or not a['reason'].strip():
            errors.append('missing_assessment_reason:'+tid)
    if set(region_map) != set(tracks):
        errors.append('candidate_assessments_not_complete')
    people = output.get('people')
    if not isinstance(people, list):
        return errors+['people_not_list'], warnings
    person_ids, assigned, uses = set(), set(), {}
    for i, p in enumerate(people):
        if not isinstance(p, dict):
            errors.append(f'person_{i}_not_object'); continue
        pid = p.get('person_id')
        if not isinstance(pid, str) or not re.fullmatch(r'person_[1-9]\d*', pid):
            errors.append(f'person_{i}_invalid_id'); continue
        if pid in person_ids:
            errors.append('duplicate_person_id:'+pid)
        person_ids.add(pid)
        if not isinstance(p.get('visual_description'), str) or not p['visual_description'].strip():
            errors.append('missing_person_description:'+pid)
        if not frames_valid(p.get('video_evidence_frame_indices'), set(range(nframes))):
            errors.append('invalid_video_evidence_frames:'+pid)
        aliases = p.get('semantic_aliases')
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            errors.append('invalid_alias_list:'+pid); aliases = []
        for alias in aliases:
            if alias not in targets:
                errors.append('unknown_semantic_alias:'+alias)
            if alias in assigned:
                errors.append('duplicate_alias_assignment:'+alias)
            assigned.add(alias)
        links = p.get('track_links')
        if not isinstance(links, list):
            errors.append('track_links_not_list:'+pid); links = []
        status = p.get('geometry_status')
        if not isinstance(status, str) or status not in {'grounded', 'semantic_only'}:
            errors.append('invalid_geometry_status:'+pid)
        if status == 'grounded' and not links:
            errors.append('grounded_person_without_track:'+pid)
        if status == 'semantic_only' and links:
            errors.append('semantic_only_person_with_track:'+pid)
        if status == 'semantic_only':
            warnings.append('semantic_only_person_not_geometrically_grounded:'+pid)
        used = set()
        for link in links:
            if not isinstance(link, dict):
                errors.append('link_not_object:'+pid); continue
            tid = link.get('track_id')
            if not isinstance(tid, str) or tid not in tracks:
                errors.append('unknown_link_track:'+pid); continue
            if tid in used:
                errors.append('duplicate_link_in_person:'+pid+':'+tid)
            used.add(tid)
            if not frames_valid(link.get('evidence_frame_indices'), tracks[tid]):
                errors.append('invalid_link_frames:'+pid+':'+tid)
            if region_map.get(tid) not in RELATIONS:
                errors.append('link_to_nonperson_or_uncertain_region:'+pid+':'+tid)
            elif link.get('relation') != RELATIONS[region_map[tid]]:
                errors.append('region_relation_mismatch:'+pid+':'+tid)
            if tid in uses and uses[tid] != pid:
                errors.append('same_unsplit_track_assigned_to_multiple_people:'+tid)
            uses[tid] = pid
    unresolved = output.get('unresolved_semantic_references')
    if not isinstance(unresolved, list):
        errors.append('unresolved_references_not_list'); unresolved = []
    unresolved_ids = set()
    for item in unresolved:
        if not isinstance(item, dict) or not isinstance(item.get('semantic_id'), str):
            errors.append('invalid_unresolved_reference'); continue
        sid = item['semantic_id']
        if sid not in targets or sid in unresolved_ids or sid in assigned:
            errors.append('invalid_or_duplicate_unresolved_id:'+sid)
        unresolved_ids.add(sid)
        if not isinstance(item.get('reason'), str) or not item['reason'].strip():
            errors.append('missing_unresolved_reason:'+sid)
    if assigned | unresolved_ids != targets:
        errors.append('semantic_reference_accounting_incomplete')
    if not isinstance(output.get('limitations'), list) or not all(
            isinstance(x, str) for x in output.get('limitations', [])):
        errors.append('limitations_not_string_list')
    return sorted(set(errors)), sorted(set(warnings))


def compile_proposal(output, claims):
    """Never overwrite source claims or convert a proposal into a truth label."""
    aliases = {a: p for p in output['people'] for a in p['semantic_aliases']}
    items = []
    for i, claim in enumerate(claims):
        e = claim['temporal_evidence']
        refs = {k: str(e[k]) for k in ('node_id', 'subject_node_id', 'object_node_id') if e.get(k) is not None}
        links = {role: aliases[s]['person_id'] for role, s in refs.items() if s in aliases}
        missing = [s for s in refs.values() if s not in aliases]
        state = 'proposed_grounded_at_listed_frames'
        if missing:
            state = 'unresolved_identity_reference'
        elif any(aliases[s]['geometry_status'] == 'semantic_only' for s in refs.values()):
            state = 'semantic_only_without_track_grounding'
        if ('subject_node_id' in links and 'object_node_id' in links
                and links['subject_node_id'] == links['object_node_id']):
            state = 'self_interaction_after_alias_resolution_requires_review'
        temporal_errors = []
        start, end = e.get('start_ratio'), e.get('end_ratio')
        numeric = lambda x: type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1
        if not numeric(start) or not numeric(end) or start >= end:
            temporal_errors.append('invalid_source_interval')
        evidence = e.get('evidence_ratios')
        if not isinstance(evidence, list) or not evidence or not all(numeric(x) for x in evidence):
            temporal_errors.append('invalid_source_evidence_positions')
        elif not temporal_errors and any(x < start-1e-9 or x > end+1e-9 for x in evidence):
            temporal_errors.append('source_evidence_outside_interval')
        items.append(dict(source_claim_index=i, original_claim=claim,
                          proposed_canonical_references=links, binding_status=state,
                          source_temporal_consistency_errors=temporal_errors,
                          semantic_support_status='not_reassessed', temporal_accuracy_status='not_reassessed'))
    return dict(artifact_type='model_proposed_diagnostic_bindings_not_benchmark_input',
                people=output['people'], track_assessments=output['track_assessments'],
                claims=items, unresolved_semantic_references=output['unresolved_semantic_references'],
                interpretation='Model-proposed identity links only. Original semantic claims/intervals are preserved. '
                'A grounded proposal is not human identity accuracy; no official graph or QA output changed.')


def font(size):
    from PIL import ImageFont
    p = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    return ImageFont.truetype(str(p), size) if p.is_file() else ImageFont.load_default()


def make_cards(native, folder, destination):
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps
    selected, per_track = set(), {}
    for t in native['tracks']:
        frames = sorted(o['frame'] for o in t['objects'])
        chosen = list(dict.fromkeys([frames[0], frames[len(frames)//2], frames[-1]]))
        per_track[t['track_name']] = chosen
        selected.update(chosen)
    video = Path(native['source_video_path'])
    if str(video).startswith('/share/') or video.is_symlink() or not video.is_file():
        raise ValueError('Use the existing regular local 2-FPS video: '+str(video))
    if sha(video) != native['source_video_sha256']:
        raise ValueError('Source video changed since native tracking')
    selected = sorted(selected)
    expression = '+'.join(f'eq(n\\,{f})' for f in selected)
    pages = []
    with tempfile.TemporaryDirectory(prefix='thg_binding_cards_') as tmp:
        if selected:
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(video),
                            '-map', '0:v:0', '-vf', 'select='+expression, '-vsync', '0', '-frames:v',
                            str(len(selected)), str(Path(tmp)/'%05d.png')],
                           check=True, capture_output=True, timeout=60)
        decoded = sorted(Path(tmp).glob('*.png'))
        if len(decoded) != len(selected):
            raise ValueError('Incomplete evidence-frame decoding')
        originals = {}
        for f, p in zip(selected, decoded):
            with Image.open(p) as im:
                originals[f] = im.convert('RGB').copy()
        tracks = native['tracks']
        for page_index, start in enumerate(range(0, len(tracks), 4)):
            subset = tracks[start:start+4]
            canvas = Image.new('RGB', (1080, 50+300*len(subset)), 'white')
            ImageDraw.Draw(canvas).text((10, 12), native['sample_id']+' | Unverified native region candidates',
                                        fill='#172336', font=font(19))
            for row, t in enumerate(subset):
                chosen = per_track[t['track_name']]
                for column, f in enumerate(chosen):
                    point = next(o for o in t['objects'] if o['frame'] == f)
                    with np.load(folder/point['mask_file'], allow_pickle=False) as z:
                        ids = z['object_ids'].tolist()
                        if ids.count(t['native_object_id']) != 1:
                            raise ValueError('Mask/native ID mismatch')
                        mask = z['masks'][ids.index(t['native_object_id'])]
                    original = originals[f]
                    if mask.shape != (original.height, original.width):
                        raise ValueError('Mask/video dimensions differ')
                    rgba = np.zeros((original.height, original.width, 4), dtype=np.uint8)
                    rgba[mask, :3] = [255, 180, 20]
                    rgba[mask, 3] = 65
                    highlighted = Image.alpha_composite(original.convert('RGBA'), Image.fromarray(rgba))
                    x1, y1, x2, y2 = point['bbox']
                    margin_x, margin_y = .2*(x2-x1), .12*(y2-y1)
                    bounds = (max(0, int(x1-margin_x)), max(0, int(y1-margin_y)),
                              min(original.width, int(x2+margin_x+1)), min(original.height, int(y2+margin_y+1)))
                    crop = highlighted.crop(bounds).convert('RGB')
                    tile = Image.new('RGB', (360, 300), '#f3f5f8')
                    fitted = ImageOps.contain(crop, (344, 244))
                    tile.paste(fitted, ((360-fitted.width)//2, (252-fitted.height)//2))
                    draw = ImageDraw.Draw(tile)
                    draw.text((8, 256), t['track_name']+' | frame '+str(f), fill='#172336', font=font(17))
                    draw.text((8, 278), f"{f/native['video_meta']['fps']:.2f} s | yellow = candidate mask", fill='#172336', font=font(13))
                    canvas.paste(tile, (column*360, 50+row*300))
            path = destination/f'track_cards_{page_index+1:02d}.jpg'
            canvas.save(path, quality=95, subsampling=0)
            pages.append(str(path))
    return pages, per_track


def prepare(args):
    base = args.project_root/'outputs/nextqa'
    native_root = args.native_root or base/'sam3_native_tracking_pilot_v1'
    graph_root = args.graph_root or base/'s06_predicted_graph_test_8564/graphs'
    out = args.output_root or base/'s05_identity_binding_pilot_v1'
    if out.resolve() in {native_root.resolve(), graph_root.resolve()}:
        raise ValueError('Output must be separate from existing predictions')
    selected = args.case or CASES
    if not selected or len(set(selected)) != len(selected) or set(selected)-set(CASES):
        raise ValueError('Choose only unique IDs from the four pilot cases')
    packets = []
    for sid in selected:
        native_file = native_root/sid/'native_tracks.json'
        graph_file = graph_root/(sid+'.json')
        native = json.loads(native_file.read_text(encoding='utf-8'))
        graph = json.loads(graph_file.read_text(encoding='utf-8'))
        if native.get('status') != 'ok' or native['sample_id'] != sid or graph['sample_id'] != sid:
            raise ValueError('Source sample/status mismatch: '+sid)
        claims, refs = source_claims(graph)
        destination = out/sid
        destination.mkdir(parents=True, exist_ok=True)
        fingerprint = dict(native_sha256=sha(native_file), source_graph_sha256=sha(graph_file),
                           script_sha256=sha(Path(__file__)), video_sha256=native['source_video_sha256'])
        write_json(destination/'source_fingerprint.json', fingerprint, immutable=True)
        images, card_frames = make_cards(native, native_file.parent, destination)
        packet = dict(sample_id=sid, video_path=native['source_video_path'],
                      video_meta=native['video_meta'], card_images=images,
                      semantic_references=refs,
                      candidate_tracks=[dict(track_id=t['track_name'], native_object_id=t['native_object_id'],
                                             card_frame_indices=card_frames[t['track_name']],
                                             observed_frame_count=t['num_frames']) for t in native['tracks']],
                      required_output_schema=schema(),
                      rules=['Assess every native candidate once, including non-person and uncertain candidates.',
                             'Assign every supplied semantic ID exactly once: to one person or to unresolved references.',
                             'A physical person can have several semantic aliases and region tracks.',
                             'Link only region types compatible with the declared relation.',
                             'Do not force geometric grounding for an untracked visible person.',
                             'Do not use human review labels; none are supplied.',
                             'Do not regenerate semantic claims or event intervals.'])
        write_json(destination/'binding_input.json', packet, immutable=True)
        packets.append((packet, claims, destination))
    config = args.model_path/'config.json'
    model_exists = config.is_file()
    weight_bytes = None
    index = args.model_path/'model.safetensors.index.json'
    if index.is_file():
        weight_bytes = json.loads(index.read_text(encoding='utf-8')).get('metadata', {}).get('total_size')
    print(json.dumps(dict(mode='run_preparation' if args.run else 'prepare_only',
                          model_path=str(args.model_path), model_config_found=model_exists,
                          indexed_weight_bytes=weight_bytes,
                          cases=[dict(sample_id=p['sample_id'], native_candidates=len(p['candidate_tracks']),
                                      semantic_reference_ids=len(p['semantic_references']), card_pages=len(p['card_images']))
                                 for p, _, _ in packets],
                          human_review_labels_used=False, benchmark_questions_or_answers_used=False,
                          source_claims_regenerated=False, output=str(out)), ensure_ascii=False, indent=2), flush=True)
    if args.gpu_inventory:
        r = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.free,memory.total', '--format=csv'],
                           capture_output=True, text=True, timeout=10)
        print(r.stdout or r.stderr, flush=True)
    return packets, out, model_exists


def extract_json(text):
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char == '{':
            try:
                value, _ = decoder.raw_decode(text[i:])
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass
    return None


def run_model(args, packets, out, model_exists):
    if not model_exists:
        raise SystemExit('Model config not found; pass --model-path with the existing Qwen3-VL-8B-Instruct directory')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or visible == '-1' or ',' in visible:
        raise SystemExit('Set CUDA_VISIBLE_DEVICES to exactly one suitable GPU')
    existing = [p['sample_id'] for p, _, folder in packets if (folder/'binding_result.json').exists()]
    if existing:
        raise SystemExit('Existing model results retained: '+', '.join(existing)
                         +'. Use --case for pending cases or a fresh --output-root.')
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    processor = Qwen3VLProcessor.from_pretrained(str(args.model_path), local_files_only=True)
    # Same BF16/SDPA/auto placement choice as the supplied S05. No silent quantization.
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model_path), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map='auto').eval()
    summaries = []
    for packet, claims, folder in packets:
        result_path = folder/'binding_result.json'
        write_json(folder/'inference_info.json', dict(model_path=str(args.model_path),
                   model_config_sha256=sha(args.model_path/'config.json'), dtype='bfloat16',
                   attention='sdpa', device_map='auto', video_fps=2.0,
                   max_new_tokens=args.max_new_tokens, do_sample=False,
                   script_sha256=sha(Path(__file__)), human_review_labels_used=False), immutable=True)
        request = {k: v for k, v in packet.items() if k not in {'video_path', 'card_images'}}
        content = [dict(type='video', video=packet['video_path'], fps=2.0)]
        content.extend(dict(type='image', image=p) for p in packet['card_images'])
        content.append(dict(type='text', text=json.dumps(request, ensure_ascii=False)))
        messages = [dict(role='system', content=[dict(type='text', text=SYSTEM)]), dict(role='user', content=content)]
        image_inputs, pairs, kwargs = process_vision_info(messages, return_video_kwargs=True,
                                                         return_video_metadata=True, image_patch_size=16)
        if not isinstance(pairs, list) or len(pairs) != 1 or not isinstance(pairs[0], tuple) or len(pairs[0]) != 2:
            raise ValueError('Expected one frames/metadata video tuple, as in supplied S05')
        frames, metadata = pairs[0]
        kwargs['video_metadata'] = [metadata]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=image_inputs, videos=[frames], padding=True,
                           return_tensors='pt', **kwargs).to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
        raw = processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)[0].strip()
        output = extract_json(raw)
        errors, warnings = validate(output, packet)
        write_json(result_path, dict(sample_id=packet['sample_id'], output=output, raw_output=raw,
                                     schema_valid=not errors, validation_errors=errors,
                                     consistency_warnings=warnings, human_review_labels_used=False,
                                     source_claims_regenerated=False,
                                     interpretation='Model-assessed correspondence; schema validity is not identity accuracy.'))
        if not errors:
            write_json(folder/'proposed_binding_graph.json', compile_proposal(output, claims))
        row = dict(sample_id=packet['sample_id'], schema_valid=not errors, validation_errors=errors,
                   canonical_people=len(output['people']) if not errors else None,
                   unresolved_semantic_references=len(output['unresolved_semantic_references']) if not errors else None)
        summaries.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)
        del inputs, generated, image_inputs, pairs, frames
        torch.cuda.empty_cache()
    write_json(out/'last_run_summary.json', dict(results=summaries,
                interpretation='Identity-binding diagnostic pilot only; official QA inputs/results unchanged.'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=_thg.ROOT)
    p.add_argument('--native-root', type=Path)
    p.add_argument('--graph-root', type=Path)
    p.add_argument('--output-root', type=Path)
    p.add_argument('--model-path', type=Path, default=_thg.VL)
    p.add_argument('--case', action='append')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    p.add_argument('--gpu-inventory', action='store_true')
    p.add_argument('--max-new-tokens', type=int, default=4096)
    args = p.parse_args()
    packets, out, exists = prepare(args)
    if args.run:
        run_model(args, packets, out, exists)


if __name__ == '__main__':
    main()
