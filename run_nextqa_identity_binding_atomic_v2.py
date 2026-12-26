"""Atomic visual binding pilot; uses the existing local Omni verifier.

Keep the two earlier binding scripts beside this file. No new weights are
downloaded. Original graphs, claims, intervals and review labels are not edited.
Only sampled-frame correspondences to one primary track are proposed; whole-track
identity, cross-track identity merging, semantic truth and event timing are NOT
established by this pilot. Default CPU preparation; use --run for inference.
"""
from __future__ import annotations

import thg_paths as _thg

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import run_nextqa_identity_binding_pilot as core
import run_nextqa_identity_binding_omni_pilot as omni

VERSION = "native_binding_atomic_visual_v2"
SLOTS = ("S1", "S2", "S3")
REGION_SYSTEM = """Inspect ONE highlighted region across sampled frames.
The top row shows the actual region pixels isolated on gray; the bottom row
shows the original context with a box. Classify the TOP isolated region, not
another person inside its context box. Gray is artificial background, not clothes.
person = a recognizable person; person_fragment = visible human body/clothing
on a person but only a partial region; reflection = person in a mirror;
non_person = an object or background; uncertain_or_mixed = unclear or inconsistent.
A hand or arm can be a person_fragment; it is not automatically a non-human object.
Do not invent actions, tools, clothing or people hidden by the mask.
Return only this small JSON object:
{"region_type":"person|person_fragment|reflection|non_person|uncertain_or_mixed",
 "appearance":"brief visible appearance, or unknown",
 "evidence_slots":["S1"],"reason":"brief visible basis"}
Select one to three existing S labels from the supplied allowed_slots.
Do not output numeric frame indices, semantic IDs, aliases or track links."""
BIND_SYSTEM = """Match ONE supplied participant description to ONE primary region.
Each candidate image has TOP isolated region pixels on gray and BOTTOM original
context. Use the TOP region to decide identity; a context box may contain others.
The description can be wrong or insufficient. Prefer visible appearance over
emotion, intent, or a guessed action. Candidate labels are anonymous and imply
no gender or role. Do not select a person merely visible beside the target mask.
Choose one primary candidate only when the shown region clearly matches.
If none matches choose no_match; if ambiguous choose uncertain. Multiple tracks
of one physical person are not merged in this task. Keep unresolved cases.
Return only:
{"decision":"matched|no_match|uncertain","candidate":null,
 "evidence_slots":[],"reason":"brief visible basis"}
For matched: candidate must be one supplied T label, evidence_slots must contain
one to three S labels belonging to that candidate. Otherwise candidate=null and
evidence_slots=[]. Do not produce people, aliases, frame numbers or extra bindings."""


def selected_slots(value, allowed):
    return (isinstance(value, list) and 1 <= len(value) <= 3
            and all(isinstance(v, str) and v in allowed for v in value)
            and len(set(value)) == len(value))


def check_region(value, slots):
    errors = []
    if not isinstance(value, dict):
        return ["response_not_object"]
    if not isinstance(value.get("region_type"), str) or value["region_type"] not in core.REGION_TYPES:
        errors.append("invalid_region_type")
    if not selected_slots(value.get("evidence_slots"), slots):
        errors.append("invalid_evidence_slots")
    for key in ("appearance", "reason"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            errors.append("missing_" + key)
    return errors


def check_choice(value, candidates):
    if not isinstance(value, dict):
        return ["response_not_object"]
    errors = []
    decision, label = value.get("decision"), value.get("candidate")
    if not isinstance(decision, str) or decision not in {"matched", "no_match", "uncertain"}:
        errors.append("invalid_decision")
    if decision == "matched":
        if not isinstance(label, str) or label not in candidates:
            errors.append("unknown_candidate")
        elif not selected_slots(value.get("evidence_slots"), candidates[label]["slot_frames"]):
            errors.append("invalid_evidence_slots")
    elif label is not None or value.get("evidence_slots") != []:
        errors.append("nonmatch_must_have_null_candidate_and_empty_slots")
    if not isinstance(value.get("reason"), str) or not value["reason"].strip():
        errors.append("missing_reason")
    return errors


def focused_cards(native, native_folder, destination):
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps
    video = Path(native["source_video_path"])
    if str(video).startswith("/share/") or video.is_symlink() or not video.is_file():
        raise ValueError("Use the existing regular local video: " + str(video))
    if core.sha(video) != native["source_video_sha256"]:
        raise ValueError("Native tracking source video has changed")
    tracks = native["tracks"]
    chosen = {}
    for track in tracks:
        frames = sorted(o["frame"] for o in track["objects"])
        if not frames:
            raise ValueError("Empty native track")
        chosen[track["track_name"]] = list(dict.fromkeys(
            [frames[0], frames[len(frames)//2], frames[-1]]))
    selected = sorted({f for frames in chosen.values() for f in frames})
    cards = []
    with tempfile.TemporaryDirectory(prefix="binding_atomic_frames_") as temp:
        if selected:
            expression = "+".join(f"eq(n\\,{f})" for f in selected)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                            "-i", str(video), "-map", "0:v:0", "-vf", "select="+expression,
                            "-vsync", "0", "-frames:v", str(len(selected)),
                            str(Path(temp)/"%05d.png")],
                           check=True, capture_output=True, timeout=60)
        decoded = sorted(Path(temp).glob("*.png"))
        if len(decoded) != len(selected):
            raise ValueError("Incomplete source frame decoding")
        originals = {}
        for frame, file in zip(selected, decoded):
            with Image.open(file) as im:
                originals[frame] = im.convert("RGB").copy()
        for track in tracks:
            tid = track["track_name"]
            canvas = Image.new("RGB", (1080, 660), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 8), "TOP: isolated target mask | BOTTOM: original context", fill="black", font=core.font(20))
            slot_frames = {}
            for column, frame in enumerate(chosen[tid]):
                slot = SLOTS[column]
                slot_frames[slot] = frame
                point = next(o for o in track["objects"] if o["frame"] == frame)
                with np.load(native_folder/point["mask_file"], allow_pickle=False) as z:
                    ids = z["object_ids"].tolist()
                    if ids.count(track["native_object_id"]) != 1:
                        raise ValueError("Mask/native ID mismatch")
                    mask = z["masks"][ids.index(track["native_object_id"])].astype(bool)
                original = originals[frame]
                array = np.array(original)
                if mask.shape != array.shape[:2]:
                    raise ValueError("Mask/frame dimensions differ")
                isolated = np.full_like(array, 170)
                isolated[mask] = array[mask]
                x1, y1, x2, y2 = map(int, point["bbox"])
                bounds = (max(0, x1-8), max(0, y1-8),
                          min(original.width, x2+9), min(original.height, y2+9))
                crop = Image.fromarray(isolated).crop(bounds)
                fit = ImageOps.contain(crop, (344, 268))
                x = column*360
                canvas.paste(fit, (x+(360-fit.width)//2, 52+(268-fit.height)//2))
                context = original.copy()
                ImageDraw.Draw(context).rectangle((x1, y1, x2, y2), outline="yellow", width=3)
                fit = ImageOps.contain(context, (344, 268))
                canvas.paste(fit, (x+(360-fit.width)//2, 344+(268-fit.height)//2))
                draw.text((x+8, 30), slot+" | isolated target", fill="black", font=core.font(17))
                draw.text((x+8, 322), slot+" | context", fill="black", font=core.font(17))
                draw.text((x+8, 620), f"Source frame {frame} | {frame/native['video_meta']['fps']:.2f} s",
                          fill="black", font=core.font(16))
            path = destination/(tid+"_focused.jpg")
            canvas.save(path, quality=95, subsampling=0)
            cards.append(dict(track_id=tid, card_image=str(path), card_sha256=core.sha(path),
                              slot_frames=slot_frames, card_frame_indices=list(slot_frames.values())))
    return cards


def prepare(args):
    base = args.project_root/"outputs/nextqa"
    selected = args.case or ["NExTQA_test_03703"]
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate case IDs")
    packets = []
    for sid in selected:
        native_file = base/"sam3_native_tracking_pilot_v1"/sid/"native_tracks.json"
        graph_file = base/"s06_predicted_graph_test_8564/graphs"/(sid+".json")
        native = json.loads(native_file.read_text(encoding="utf-8"))
        graph = json.loads(graph_file.read_text(encoding="utf-8"))
        if native.get("status") != "ok" or native["sample_id"] != sid or graph["sample_id"] != sid:
            raise ValueError("Source sample mismatch")
        claims, references = core.source_claims(graph)
        folder = args.output_root/sid
        folder.mkdir(parents=True, exist_ok=True)
        core.write_json(folder/"source_fingerprint.json", dict(
            runner_sha256=core.sha(Path(__file__)), native_sha256=core.sha(native_file),
            graph_sha256=core.sha(graph_file), video_sha256=native["source_video_sha256"]), immutable=True)
        cards = focused_cards(native, native_file.parent, folder)
        packet = dict(sample_id=sid, video_meta=native["video_meta"],
                      semantic_references=references, candidate_tracks=cards)
        core.write_json(folder/"binding_input.json", packet, immutable=True)
        packets.append((packet, claims, folder))
        print("PREPARED:", sid, len(cards), "isolated-mask cards;", len(references), "semantic references", flush=True)
    return packets


def descriptions(packet, semantic_id):
    # Remove identifier tokens from descriptions; do not show gender/number in ID names.
    values = []
    for item in packet["semantic_references"][semantic_id]:
        text = item.get("description", "")
        for sid in sorted(packet["semantic_references"], key=len, reverse=True):
            import re
            text = re.sub(r"(?<!\w)"+re.escape(sid)+r"(?!\w)", "participant", text)
        if text and text not in values:
            values.append(text)
    return values


def choice_candidates(cards, offset):
    order = sorted(cards, key=lambda c: c["track_id"])
    if offset:
        order = list(reversed(order))
    return {f"T{i+1}": card for i, card in enumerate(order)}


def resolve_choices(rows, candidate_orders):
    if len(rows) != 2 or any(not row["schema_valid"] for row in rows):
        return None, "invalid_atomic_response"
    selected = []
    for row, candidates in zip(rows, candidate_orders):
        value = row["output"]
        if value["decision"] != "matched":
            return None, "one_or_both_orders_"+value["decision"]
        card = candidates[value["candidate"]]
        selected.append((card, value["evidence_slots"]))
    if selected[0][0]["track_id"] != selected[1][0]["track_id"]:
        return None, "candidate_order_disagreement"
    card = selected[0][0]
    frames = sorted({card["slot_frames"][slot] for _, slots in selected for slot in slots})
    return dict(track_id=card["track_id"], evidence_frame_indices=frames), "two_order_consistent_proposal"


def assemble(packet, assessments, bindings):
    region_rows = []
    for card in packet["candidate_tracks"]:
        row = assessments[card["track_id"]]
        if row["schema_valid"]:
            value = row["output"]
            kind, slots, reason = value["region_type"], value["evidence_slots"], value["reason"]
        else:
            kind, slots, reason = "uncertain_or_mixed", list(card["slot_frames"]), "Invalid region assessment; retained as uncertain."
        region_rows.append(dict(track_id=card["track_id"], region_type=kind,
                                evidence_frame_indices=[card["slot_frames"][s] for s in slots], reason=reason))
    kinds = {r["track_id"]: r["region_type"] for r in region_rows}
    grouped, unresolved = {}, []
    for sid in packet["semantic_references"]:
        item = bindings[sid]
        if item["mapping"] is None:
            unresolved.append(dict(semantic_id=sid, reason=item["status"]))
            continue
        mapping = item["mapping"]
        tid = mapping["track_id"]
        if tid not in grouped:
            grouped[tid] = dict(person_id=f"person_{len(grouped)+1}",
                visual_description=assessments[tid]["output"]["appearance"],
                semantic_aliases=[], geometry_status="grounded",
                video_evidence_frame_indices=[], track_links=[dict(track_id=tid,
                    relation=core.RELATIONS[kinds[tid]], evidence_frame_indices=[])])
        person = grouped[tid]
        person["semantic_aliases"].append(sid)
        frames = sorted(set(person["video_evidence_frame_indices"]+mapping["evidence_frame_indices"]))
        person["video_evidence_frame_indices"] = frames
        person["track_links"][0]["evidence_frame_indices"] = frames
    return dict(track_assessments=region_rows, people=list(grouped.values()),
        unresolved_semantic_references=unresolved, limitations=[
            "Only sampled-mask evidence and one primary track per semantic reference are used.",
            "Order agreement and schema validity do not establish visual accuracy or whole-track identity.",
            "No whole-video participant completeness, cross-track identity merging or event timing is verified."])


class Predictor:
    def __init__(self, args):
        import torch
        from transformers import Qwen2_5OmniProcessor
        from qwen_omni_utils import process_mm_info
        sys.path.insert(0, str(args.project_root))
        import run_thg_nextqa_identity_temporal as base
        if not torch.cuda.is_available():
            raise RuntimeError("No visible CUDA GPU")
        print("Loading the previously used local Omni verifier:", args.model_path, flush=True)
        self.processor = Qwen2_5OmniProcessor.from_pretrained(str(args.model_path), local_files_only=True)
        self.model = base.load_model("backbone", args.model_path, None, None)
        self.torch, self.process, self.max_tokens = torch, process_mm_info, args.max_new_tokens
        print("MODEL LOADED: no adapters; images only", flush=True)

    def __call__(self, system, content):
        messages = [dict(role="system", content=[dict(type="text", text=system)]),
                    dict(role="user", content=content)]
        audios, images, videos = self.process(messages, use_audio_in_video=False)
        text = self.processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=text, audio=audios, images=images, videos=videos,
                                return_tensors="pt", padding=True, use_audio_in_video=False)
        inputs = inputs.to("cuda:0").to(self.model.dtype)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_tokens,
                do_sample=False, eos_token_id=151645, pad_token_id=151643)
        raw = self.processor.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        del inputs, generated, audios, images, videos
        self.torch.cuda.empty_cache()
        return raw


def image_content(card):
    return dict(type="image", image=card["card_image"], max_pixels=1536*28*28)


def atomic_call(path, system, content, validator, predict):
    import re
    signature = hashlib.sha256(json.dumps(
        dict(system=system, content=content), sort_keys=True).encode()).hexdigest()
    if path.exists():
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["input_sha256"] != signature:
            raise ValueError("Atomic input changed; refusing to reuse predictions")
    else:
        row = dict(input_sha256=signature, raw_output=predict(system, content))
    row.setdefault("parser_original", {
        k: row.get(k) for k in ("output", "schema_valid", "validation_errors")
    })
    repairs = []
    pattern = re.compile(
        r'(?P<field>"candidate"\s*:\s*)(?P<label>T[1-9]\d*)(?=\s*[,}])'
        r'|"(?:\\.|[^"\\])*"'
    )
    def quote(match):
        label = match.group("label")
        if label is None:
            return match.group(0)
        repairs.append(label)
        return match.group("field") + json.dumps(label)
    normalized = pattern.sub(quote, row["raw_output"])
    value = core.extract_json(normalized)
    errors = validator(value)
    warnings = []
    if isinstance(value, dict):
        for key in ("appearance", "reason"):
            text = value.get(key)
            if isinstance(text, str) and re.sub(
                r"[^a-z]+", " ", text.casefold()).strip() in {
                    "brief visible appearance",
                    "brief visible appearance or unknown",
                    "brief visible basis"
                }:
                warnings.append(key)
    row.update(output=value, schema_valid=not errors, validation_errors=errors,
               normalized_raw_output=normalized, quoted_candidate_labels=repairs,
               explanation_quality_warnings=warnings,
               parser_revision="candidate_quote_v1")
    core.write_json(path, row)
    print("PARSED:", path.name, "valid=", not errors,
          "repairs=", repairs, flush=True)
    return row



def run_case(packet, claims, folder, predict):
    assessments = {}
    for number, card in enumerate(packet["candidate_tracks"], 1):
        tid = card["track_id"]
        print(f"REGION {number}/{len(packet['candidate_tracks'])}: {tid}", flush=True)
        content = [image_content(card), dict(type="text", text=json.dumps(dict(
            allowed_slots=list(card["slot_frames"]), task="Classify only this isolated target region.")))]
        row = atomic_call(folder/"atomic"/(tid+".json"), REGION_SYSTEM, content,
                          lambda value: check_region(value, card["slot_frames"]), predict)
        assessments[tid] = row
        print("REGION RESULT:", tid, json.dumps(row["output"], ensure_ascii=False), flush=True)
    eligible = [card for card in packet["candidate_tracks"]
                if assessments[card["track_id"]]["schema_valid"]
                and assessments[card["track_id"]]["output"]["region_type"] in {"person", "person_fragment"}]
    bindings = {}
    for number, sid in enumerate(packet["semantic_references"], 1):
        print(f"REFERENCE {number}/{len(packet['semantic_references'])}: {sid}", flush=True)
        rows, orders = [], []
        if eligible:
            for offset in (0, 1):
                candidates = choice_candidates(eligible, offset)
                orders.append(candidates)
                # No region model descriptions or original semantic ID names are supplied.
                # Match the source description directly to the images, in two orders.
                content = []
                for label, card in candidates.items():
                    content.extend([dict(type="text", text=f"Candidate {label}; allowed_slots={list(card['slot_frames'])}"), image_content(card)])
                content.append(dict(type="text", text=json.dumps(dict(
                    participant_descriptions=descriptions(packet, sid),
                    task="Choose one primary candidate or abstain."), ensure_ascii=False)))
                path = folder/"atomic"/(f"reference_{number:02d}_order_{offset+1}.json")
                rows.append(atomic_call(path, BIND_SYSTEM, content,
                    lambda value: check_choice(value, candidates), predict))
            mapping, status = resolve_choices(rows, orders)
        else:
            mapping, status = None, "no_visually_eligible_candidates"
        bindings[sid] = dict(mapping=mapping, status=status)
        print("BINDING:", sid, json.dumps(bindings[sid], ensure_ascii=False), flush=True)
    output = assemble(packet, assessments, bindings)
    errors, warnings = core.validate(output, packet)
    record = dict(version=VERSION, sample_id=packet["sample_id"], output=output,
                  schema_valid=not errors, validation_errors=errors,
                  consistency_warnings=warnings, primary_bindings=bindings,
                  human_review_labels_used=False, source_claims_regenerated=False)
    core.write_json(folder/"binding_result.json", record)
    if not errors:
        core.write_json(folder/"proposed_binding_graph.json", core.compile_proposal(output, claims))
    return dict(sample_id=packet["sample_id"], schema_valid=not errors,
                validation_errors=errors, mapped_references=sum(b["mapping"] is not None for b in bindings.values()),
                total_references=len(bindings), region_response_errors=sum(not r["schema_valid"] for r in assessments.values()),
                unresolved_semantic_references=output["unresolved_semantic_references"])



def cached_bbox_cards(task, destination):
    import math
    from fractions import Fraction
    from PIL import Image, ImageDraw, ImageOps

    video = Path(task['video_path'])
    if str(video).startswith('/share/') or video.is_symlink() or not video.is_file():
        raise ValueError('Use the existing regular local video: '+str(video))

    cache_path = Path(task['cache_path'])
    if core.sha(cache_path) != task['cache_sha256']:
        raise ValueError('Source cache changed')
    cache = json.loads(cache_path.read_text())

    probe = subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_frames,avg_frame_rate',
        '-of', 'json', str(video)
    ], check=True, capture_output=True, text=True, timeout=15)
    stream = json.loads(probe.stdout)['streams'][0]
    meta = cache['video_meta']
    if any(int(stream[k]) != int(meta[k]) for k in ('width', 'height')):
        raise ValueError('Video dimensions differ from cached geometry')
    if abs(float(Fraction(stream['avg_frame_rate']))-float(meta['fps'])) > .01:
        raise ValueError('Video FPS differs from cached geometry')
    if str(stream.get('nb_frames', '')).isdigit():
        if int(stream['nb_frames']) != int(meta['total_frames']):
            raise ValueError('Video frame count differs from cached geometry')

    tracks = [t for t in cache.get('tracks', []) if t.get('objects')]
    names = [str(t['track_name']) for t in tracks]
    if len(set(names)) != len(names) or set(names) != set(task['candidate_track_ids']):
        raise ValueError('Candidate inventory changed or is ambiguous')

    selections = []
    for track in tracks:
        points = sorted(track['objects'], key=lambda x: x['frame'])
        frames = [p['frame'] for p in points]
        if len(set(frames)) != len(frames):
            raise ValueError('Duplicate cached frames')
        if any(type(f) is not int or f < 0 or f >= meta['total_frames'] for f in frames):
            raise ValueError('Invalid cached frame index')
        selections.append([
            points[i] for i in sorted({0, len(points)//2, len(points)-1})
        ])

    wanted = sorted({p['frame'] for selected in selections for p in selected})
    cards = []
    with tempfile.TemporaryDirectory(prefix='thg_cached_cards_') as tmp:
        expression = '+'.join('eq(n\\,%d)' % f for f in wanted)
        subprocess.run([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-i', str(video), '-map', '0:v:0', '-vf', 'select='+expression,
            '-vsync', '0', '-frames:v', str(len(wanted)),
            str(Path(tmp)/'%05d.png')
        ], check=True, capture_output=True, timeout=90)

        decoded = sorted(Path(tmp).glob('*.png'))
        if len(decoded) != len(wanted):
            raise ValueError('Incomplete evidence-frame decoding')

        originals = {}
        for frame, image_path in zip(wanted, decoded):
            with Image.open(image_path) as image:
                originals[frame] = image.convert('RGB').copy()
            if originals[frame].size != (meta['width'], meta['height']):
                raise ValueError('Decoded dimensions differ from cached geometry')

        for number, (track, selected) in enumerate(zip(tracks, selections)):
            canvas = Image.new('RGB', (768, 520), '#f3f5f8')
            slots = {}
            for column, point in enumerate(selected):
                frame = point['frame']
                image = originals[frame]
                box = point['bbox']
                if len(box) != 4 or any(
                    type(x) not in (int, float) or not math.isfinite(x)
                    for x in box
                ):
                    raise ValueError('Invalid cached bounding box')

                x1, y1, x2, y2 = box
                bounds = (
                    max(0, math.floor(x1)), max(0, math.floor(y1)),
                    min(image.width, math.ceil(x2)),
                    min(image.height, math.ceil(y2))
                )
                if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                    raise ValueError('Empty cached bounding box')

                slot = 'S'+str(column+1)
                slots[slot] = frame
                crop = image.crop(bounds)
                context = image.copy()
                ImageDraw.Draw(context).rectangle(
                    bounds, outline='#E07020', width=3
                )
                for y, picture in ((30, crop), (290, context)):
                    fitted = ImageOps.contain(picture, (248, 220))
                    canvas.paste(fitted, (
                        column*256+(256-fitted.width)//2,
                        y+(220-fitted.height)//2
                    ))
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (column*256+6, 8),
                    slot+' | frame '+str(frame), fill='#172336'
                )
                draw.text(
                    (column*256+6, 266),
                    'Context; orange box = candidate', fill='#172336'
                )

            image_path = destination/('cached_%03d.jpg' % number)
            canvas.save(image_path, quality=95, subsampling=0)
            cards.append(dict(
                track_id='cached_%03d' % number,
                source_track_name=str(track['track_name']),
                card_image=str(image_path),
                image_sha256=core.sha(image_path),
                slot_frames=slots,
                card_frame_indices=list(slots.values())
            ))
    return cards, meta


def cached_batch_main():
    import re
    import time
    from collections import Counter
    global REGION_SYSTEM, BIND_SYSTEM, descriptions

    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-queue', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, default=_thg.ROOT)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--max-new-tokens', type=int, default=192)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()

    args.model_path, _ = omni.choose_model(args.project_root, args.model_path)
    args.output_root = args.output_root or args.project_root / (
        'outputs/nextqa/s05_cached_identity_binding_batch_v1'
    )
    tasks = [
        json.loads(line) for line in args.batch_queue.read_text().splitlines()
        if line.strip()
    ]
    ids = [t['video_job_id'] for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate video tasks')

    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if args.run and (not visible or ',' in visible or visible == '-1'):
        raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly one GPU')

    protocol = dict(
        version='cached_bbox_binding_batch_v1',
        runner_sha256=core.sha(Path(__file__)),
        queue_sha256=core.sha(args.batch_queue),
        helper_sha256=core.sha(Path(core.__file__)),
        model_path=str(args.model_path),
        model_config_sha256=core.sha(args.model_path/'config.json'),
        max_new_tokens=args.max_new_tokens,
        evidence='bbox crops and original contexts; no masks',
        matching_orders=2,
        human_labels_used=False,
        benchmark_questions_answers_used=False,
        output_scope='model-proposed sampled-frame links; source graphs are not rewritten'
    )
    core.write_json(args.output_root/'protocol.json', protocol, immutable=True)

    REGION_SYSTEM = '''Inspect one candidate across sampled frames.
TOP: original bounding-box CROP, NOT a segmentation mask.
BOTTOM: original context; orange box indicates the candidate.
A crop can contain several people. Classify the actual candidate conservatively;
if mixed or drifting, use uncertain_or_mixed. Do not invent hidden people/actions.
Return only JSON with:
region_type: person, person_fragment, reflection, non_person, or uncertain_or_mixed;
appearance: specific visible appearance;
evidence_slots: one to three supplied S labels;
reason: specific visible basis.
Do not copy placeholder descriptions.'''

    BIND_SYSTEM = '''Match the TARGET participant in the supplied claim descriptions
to one candidate using visible appearance. TOP images are bounding-box crops,
NOT masks; BOTTOM images are contexts. Crops may contain several people.
The target role is node_id for an attribute/action actor, subject_node_id for
an interaction subject, or object_node_id for an interaction object.
Other participant tokens are anonymous. Descriptions may be wrong.
Choose no_match or uncertain when appropriate. Do not force a match to an
ambiguous crop or use emotion/intent alone.
Return only JSON with:
decision: matched, no_match, or uncertain;
candidate: a QUOTED supplied T label for matched, otherwise null;
evidence_slots: one to three valid S labels for matched, otherwise [];
reason: specific visible basis.'''

    def batch_descriptions(packet, semantic_id):
        return [
            json.dumps(dict(
                claim_type=item['claim_type'],
                target_role=item['reference_role'],
                description=re.sub(
                    r'\b[A-Za-z]+_\d+\b', 'participant', item['description']
                )
            ), ensure_ascii=False)
            for item in packet['semantic_references'][semantic_id]
        ]
    descriptions = batch_descriptions

    predictor = None
    class ModelLoadFailure(RuntimeError):
        pass

    def predict(system, content):
        nonlocal predictor
        if predictor is None:
            try:
                predictor = Predictor(args)
            except Exception as exc:
                raise ModelLoadFailure(str(exc)) from exc
        return predictor(system, content)

    results = []
    for index, task in enumerate(tasks, 1):
        started = time.monotonic()
        key = hashlib.sha256(task['video_job_id'].encode()).hexdigest()[:20]
        folder = args.output_root/key
        folder.mkdir(parents=True, exist_ok=True)
        row = dict(
            video_job_id=task['video_job_id'],
            total_references=len(task['references']),
            mapped_references=0
        )
        print('VIDEO %d/%d:' % (index, len(tasks)),
              task['sample_graph_id'], flush=True)
        try:
            if core.sha(Path(task['cache_path'])) != task['cache_sha256']:
                raise ValueError('Source cache changed')
            core.write_json(folder/'source_task.json', task, immutable=True)
            complete = folder/'batch_completed.json'

            if complete.exists():
                row = json.loads(complete.read_text())
                print('RESUMED:', row['status'], flush=True)

            elif not task['candidate_track_ids']:
                row['status'] = 'no_cached_candidates'
                core.write_json(complete, row)

            else:
                packet_path = folder/'binding_input.json'
                if packet_path.exists():
                    packet = json.loads(packet_path.read_text())
                    for card in packet['candidate_tracks']:
                        if core.sha(Path(card['card_image'])) != card['image_sha256']:
                            raise ValueError('Saved evidence card changed')
                else:
                    cards, meta = cached_bbox_cards(task, folder)
                    unique = {
                        json.dumps(claim, sort_keys=True): claim
                        for reference in task['references']
                        for claim in reference['claims']
                    }
                    graph = dict(structured_evidence_text='\n'.join(unique))
                    _, all_refs = core.source_claims(graph)
                    refs = {
                        reference['semantic_id']:
                            all_refs[reference['semantic_id']]
                        for reference in task['references']
                    }
                    packet = dict(
                        sample_id=task['sample_graph_id'],
                        video_meta=meta,
                        semantic_references=refs,
                        candidate_tracks=cards,
                        source_video_sha256=core.sha(Path(task['video_path']))
                    )
                    core.write_json(packet_path, packet, immutable=True)

                if not args.run:
                    row['status'] = 'prepared'
                else:
                    claims = list({
                        json.dumps(claim, sort_keys=True): claim
                        for reference in task['references']
                        for claim in reference['claims']
                    }.values())
                    result = run_case(packet, claims, folder, predict)
                    record = json.loads(
                        (folder/'binding_result.json').read_text()
                    )
                    record['output']['limitations'] = [
                        'Bounding-box crop correspondence at sampled frames only; no masks or whole-track identity verification.',
                        'Two-order agreement is not human identity accuracy.'
                    ]
                    record['source_track_lookup'] = {
                        card['track_id']: card['source_track_name']
                        for card in packet['candidate_tracks']
                    }
                    core.write_json(folder/'binding_result.json', record)
                    if result['schema_valid']:
                        core.write_json(
                            folder/'proposed_binding_graph.json',
                            core.compile_proposal(record['output'], claims)
                        )
                    row.update(result)
                    row['status'] = (
                        'ok' if result['schema_valid'] else 'invalid_output'
                    )
                    row['mapped_reference_occurrences'] = sum(
                        reference['reference_occurrences']
                        for reference in task['references']
                        if record['primary_bindings'][
                            reference['semantic_id']
                        ]['mapping'] is not None
                    )
                    core.write_json(complete, row)

        except Exception as exc:
            row.update(
                status='error',
                error=type(exc).__name__+': '+str(exc)
            )
            core.write_json(folder/'batch_error.json', row)
            if isinstance(exc, ModelLoadFailure):
                raise
            if predictor is not None and hasattr(predictor, 'torch'):
                predictor.torch.cuda.empty_cache()

        row['elapsed_seconds'] = round(time.monotonic()-started, 2)
        results.append(row)
        summary = dict(
            video_jobs=len(tasks),
            total_reference_pairs=sum(len(t['references']) for t in tasks),
            processed_video_jobs=len(results),
            statuses=dict(Counter(r['status'] for r in results)),
            mapped_reference_proposals=sum(
                r['mapped_references'] for r in results
            ),
            mapped_reference_occurrences=sum(
                r.get('mapped_reference_occurrences', 0) for r in results
            ),
            results=results,
            interpretation='Sampled-frame model correspondence proposals, not human accuracy; no source graph or QA output modified.'
        )
        core.write_json(args.output_root/'summary.json', summary)
        print(json.dumps({
            k: v for k, v in row.items()
            if k != 'unresolved_semantic_references'
        }, ensure_ascii=False), flush=True)

    print('BATCH FINISHED:', args.output_root/'summary.json', flush=True)



def cached_pairwise_retry_main():
    import re
    from collections import Counter
    from types import SimpleNamespace
    from PIL import Image
    import check_nextqa_cross_id_tracks as geom

    p = argparse.ArgumentParser()
    p.add_argument('--retry-pairwise', action='store_true')
    p.add_argument('--project-root', type=Path, default=_thg.ROOT)
    p.add_argument('--batch-root', type=Path)
    p.add_argument('--model-path', type=Path)
    p.add_argument('--max-new-tokens', type=int, default=160)
    p.add_argument('--run', action='store_true')
    args = p.parse_args()

    batch = args.batch_root or args.project_root / (
        'outputs/nextqa/s05_cached_identity_binding_batch_v1'
    )
    out = batch/'pairwise_retry'
    old_summary = json.loads((batch/'summary.json').read_text())
    if old_summary['processed_video_jobs'] != old_summary['video_jobs']:
        raise ValueError('Finish the original batch first')

    args.model_path, _ = omni.choose_model(args.project_root, args.model_path)
    protocol = dict(
        version='cached_single_candidate_retry_v1',
        runner_sha256=core.sha(Path(__file__)),
        source_protocol_sha256=core.sha(batch/'protocol.json'),
        model_path=str(args.model_path),
        model_config_sha256=core.sha(args.model_path/'config.json'),
        max_new_tokens=args.max_new_tokens,
        region_dedup_rules=dict(
            mean_iou=.95, common_frames=3,
            both_track_frame_coverage=.9, high_iou_fraction=.9
        ),
        scope='Previously unresolved references only; single-candidate judgments and a second positive check.',
        evidence='Existing bbox crops only; context row removed; no human labels or QA used'
    )
    core.write_json(out/'protocol.json', protocol, immutable=True)

    plans = []
    retained = 0
    for source_file in sorted(batch.glob('*/binding_result.json')):
        record = json.loads(source_file.read_text())
        pending = [
            sid for sid, b in record['primary_bindings'].items()
            if b['mapping'] is None
        ]
        retained += sum(
            b['mapping'] is not None
            for b in record['primary_bindings'].values()
        )
        if pending:
            plans.append((source_file, record, pending))

    print(
        'RETRY PLAN:', len(plans), 'videos;',
        sum(len(x[2]) for x in plans), 'unresolved references;',
        retained, 'previous proposals retained separately',
        flush=True
    )
    if not args.run:
        print('Plan only; add --run to infer. No CUDA loaded.', flush=True)
        return

    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or visible == '-1' or ',' in visible:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to one GPU')

    system = '''Compare ONE target participant description with ONE candidate image.
No candidate selection is required. The image shows only original bounding-box
CROP pixels at sampled frames; it is NOT a mask. A crop may contain several people.
Judge the target person inside the crop, never an unseen person.
Prefer face, hair, clothing and visible participant role.
Emotion, guessed intent and generic actions alone do not establish identity.
If the target is not distinguishable, descriptions conflict, or several people
could fit, return uncertain. If clearly another person or a nonhuman region,
return different. Return match only with a clear visible basis.
Return exactly JSON with decision (match, different, or uncertain) and reason
(specific visible evidence). Do not output candidate IDs, T labels, S labels,
frame lists or aliases.'''

    def validate(value):
        if not isinstance(value, dict):
            return ['response_not_object']
        errors = []
        if value.get('decision') not in ('match', 'different', 'uncertain'):
            errors.append('invalid_decision')
        if not isinstance(value.get('reason'), str) or not value['reason'].strip():
            errors.append('missing_reason')
        return errors

    predictor = None
    def predict(a, b):
        nonlocal predictor
        if predictor is None:
            predictor = Predictor(args)
        return predictor(a, b)

    rules = SimpleNamespace(
        iou_threshold=.95, min_common_frames=3,
        min_smaller_coverage=.9, min_high_iou_fraction=.9
    )
    aggregate = []

    for vi, (source_file, record, pending) in enumerate(plans, 1):
        folder = out/source_file.parent.name
        folder.mkdir(parents=True, exist_ok=True)

        packet_file = source_file.parent/'binding_input.json'
        packet = json.loads(packet_file.read_text())
        task = json.loads((source_file.parent/'source_task.json').read_text())
        cache_path = Path(task['cache_path'])

        if core.sha(cache_path) != task['cache_sha256']:
            raise ValueError('Source cache changed: '+str(cache_path))

        core.write_json(
            folder/'source_fingerprint.json',
            dict(
                binding_sha256=core.sha(source_file),
                packet_sha256=core.sha(packet_file),
                cache_sha256=task['cache_sha256']
            ),
            immutable=True
        )
        tracks = {
            str(t['track_name']): geom.boxes(t['objects'])
            for t in json.loads(cache_path.read_text())['tracks']
            if t.get('objects')
        }
        cards = sorted(
            packet['candidate_tracks'], key=lambda c: c['track_id']
        )
        points = {
            c['track_id']: tracks[c['source_track_name']] for c in cards
        }

        def same_region(a, b):
            m = geom.compare(
                points[a['track_id']], points[b['track_id']], rules
            )
            return (
                m['high_overlap_candidate']
                and m['common_fraction_of_source'] >= .9
                and m['common_fraction_of_target'] >= .9
            )

        groups = []
        for card in cards:
            if core.sha(Path(card['card_image'])) != card['image_sha256']:
                raise ValueError('Evidence image changed')
            for group in groups:
                if all(same_region(card, other) for other in group):
                    group.append(card)
                    break
            else:
                groups.append([card])

        representatives = []
        for gi, group in enumerate(groups):
            card = sorted(
                group,
                key=lambda c: (-len(points[c['track_id']]), c['track_id'])
            )[0]
            crop_path = folder/('region_%03d.jpg' % gi)
            with Image.open(card['card_image']) as image:
                if image.size != (768, 520):
                    raise ValueError('Unexpected cached evidence-card layout')
                image.crop((0, 0, 768, 256)).save(
                    crop_path, quality=95, subsampling=0
                )
            representatives.append(dict(
                card=card,
                image=str(crop_path),
                image_sha256=core.sha(crop_path),
                members=[c['source_track_name'] for c in group]
            ))

        print(
            'RETRY VIDEO %d/%d:' % (vi, len(plans)),
            packet['sample_id'],
            len(cards), 'cards ->', len(groups), 'region groups;',
            len(pending), 'references',
            flush=True
        )
        results = {}

        for sid in pending:
            key = hashlib.sha256(sid.encode()).hexdigest()[:12]
            dest = folder/key
            dest.mkdir(parents=True, exist_ok=True)
            descriptions = []

            for item in packet['semantic_references'][sid]:
                text = re.sub(
                    r'\b[A-Za-z]+_\d+\b', 'participant',
                    item['description']
                )
                descriptions.append(dict(
                    claim_type=item['claim_type'],
                    target_role=item['reference_role'],
                    description=text
                ))

            judgments = []
            for gi, rep in enumerate(representatives):
                content = [
                    dict(
                        type='image', image=rep['image'],
                        max_pixels=768*256
                    ),
                    dict(type='text', text=json.dumps(dict(
                        target_descriptions=descriptions,
                        image_sha256=rep['image_sha256'],
                        task='Judge this single cropped region only.'
                    ), ensure_ascii=False))
                ]
                row = atomic_call(
                    dest/('region_%03d.json' % gi),
                    system, content, validate, predict
                )
                judgments.append(row)

            positives = [
                i for i, r in enumerate(judgments)
                if r['schema_valid']
                and r['output']['decision'] == 'match'
            ]
            answer = dict(
                mapping=None,
                status='no_clear_match',
                positive_region_groups=positives
            )

            if any(not r['schema_valid'] for r in judgments):
                answer['status'] = 'invalid_pairwise_response'
            elif len(positives) > 1:
                answer['status'] = 'multiple_region_groups_match'
            elif len(positives) == 1:
                rep = representatives[positives[0]]
                content = [
                    dict(
                        type='image', image=rep['image'],
                        max_pixels=768*256
                    ),
                    dict(type='text', text=json.dumps(dict(
                        target_descriptions=descriptions,
                        image_sha256=rep['image_sha256'],
                        task='Independently check for contradictions or another person fitting the description. Return match only if the target is clearly identifiable in this crop.'
                    ), ensure_ascii=False))
                ]
                check = atomic_call(
                    dest/'positive_check.json',
                    system, content, validate, predict
                )
                answer['status'] = 'positive_check_not_confirmed'

                if (
                    check['schema_valid']
                    and check['output']['decision'] == 'match'
                ):
                    answer.update(
                        status='unique_region_positive_checked_proposal',
                        mapping=dict(
                            primary_track_name=rep['card']['source_track_name'],
                            geometric_duplicate_region_tracks=rep['members'],
                            presented_frame_indices=rep['card']['card_frame_indices']
                        ),
                        uncertain_alternative_groups=[
                            i for i, r in enumerate(judgments)
                            if r['output']['decision'] == 'uncertain'
                        ]
                    )

            results[sid] = answer
            print(
                'PAIRWISE:', sid,
                json.dumps(answer, ensure_ascii=False), flush=True
            )
            core.write_json(
                folder/'retry_result.json',
                dict(
                    sample_id=packet['sample_id'],
                    results=results,
                    region_groups=[
                        dict(
                            primary_track_name=r['card']['source_track_name'],
                            members=r['members']
                        )
                        for r in representatives
                    ],
                    interpretation='Post-hoc model proposals at presented frames; geometric grouping does not establish physical identity or whole-track accuracy.'
                )
            )

        aggregate.append(dict(
            sample_id=packet['sample_id'],
            results=results,
            mapped_occurrences=sum(
                r['reference_occurrences']
                for r in task['references']
                if r['semantic_id'] in results
                and results[r['semantic_id']]['mapping'] is not None
            )
        ))
        all_results = [
            r for video in aggregate for r in video['results'].values()
        ]
        summary = dict(
            planned_videos=len(plans),
            processed_videos=len(aggregate),
            planned_reference_pairs=sum(len(x[2]) for x in plans),
            processed_reference_pairs=len(all_results),
            prior_consistent_reference_proposals=retained,
            statuses=dict(Counter(r['status'] for r in all_results)),
            new_reference_proposals=sum(
                r['mapping'] is not None for r in all_results
            ),
            new_reference_occurrence_proposals=sum(
                v['mapped_occurrences'] for v in aggregate
            ),
            interpretation='Targeted recovery proposals, not human identity accuracy; original batch results and graph inputs are unchanged.'
        )
        core.write_json(out/'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    print('PAIRWISE RETRY FINISHED:', out/'summary.json', flush=True)


def main():
    if "--retry-pairwise" in sys.argv:
        return cached_pairwise_retry_main()
    if "--batch-queue" in sys.argv:
        return cached_batch_main()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=_thg.ROOT)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--case", action="append", choices=core.CASES)
    p.add_argument("--max-new-tokens", type=int, default=320)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if args.max_new_tokens < 1:
        p.error("max-new-tokens must be positive")
    args.model_path, source = omni.choose_model(args.project_root, args.model_path)
    base = args.project_root/"outputs/nextqa"
    args.output_root = args.output_root or base/"s05_identity_binding_atomic_v2"
    if args.output_root.resolve() in {(base/name).resolve() for name in (
            "s05_identity_binding_pilot_v1", "s05_identity_binding_omni_pilot_v1",
            "sam3_native_tracking_pilot_v1", "s06_predicted_graph_test_8564/graphs")}:
        p.error("Use a separate atomic-v2 output directory")
    protocol = dict(version=VERSION, runner_sha256=core.sha(Path(__file__)),
        binding_helper_sha256=core.sha(Path(core.__file__)), model_path=str(args.model_path),
        model_config_sha256=core.sha(args.model_path/"config.json"),
        model_path_record_source=source, max_new_tokens=args.max_new_tokens,
        image_max_pixels=1536*28*28, audio_used=False, video_fed_to_model=False,
        evidence="isolated native-mask pixels plus original sampled-frame context",
        matching_orders=2, primary_tracks_per_reference=1,
        human_review_labels_used=False, benchmark_answers_used=False)
    core.write_json(args.output_root/"protocol.json", protocol, immutable=True)
    packets = prepare(args)
    print("MODEL PATH:", args.model_path, flush=True)
    if not args.run:
        print("PREPARE PASS: no torch, model or CUDA loaded", flush=True)
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or visible == "-1" or "," in visible:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU")
    predictor = None
    def predict(system, content):
        nonlocal predictor
        if predictor is None:
            predictor = Predictor(args)
        return predictor(system, content)
    results = []
    for packet, claims, folder in packets:
        result = run_case(packet, claims, folder, predict)
        results.append(result)
        core.write_json(args.output_root/"last_run_summary.json", dict(version=VERSION, results=results))
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print("DONE: model-proposed sampled-frame bindings; not human identity accuracy.", flush=True)


if __name__ == "__main__":
    main()
