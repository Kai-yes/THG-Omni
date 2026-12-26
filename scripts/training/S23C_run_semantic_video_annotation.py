#!/usr/bin/env python3
"""Run frozen Qwen2.5-Omni semantic video annotation for S23B packages.

The annotator receives only video/audio, a node-labelled contact sheet, and the
frozen annotation protocol. Existing benchmark questions, answers, solutions,
options and predictions are absent from the S23B manifests.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import av
import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration


ROOT = _thg.ROOT
MODEL = _thg.OMNI
PACKAGE_ROOT = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
OUTPUT_ROOT = ROOT / "outputs/training/s23c_semantic_video_annotations_v1"
VALID_SPLITS = {"train", "development", "final_test"}
VIDEO_FPS = 0.5
VIDEO_MIN_PIXELS = 28 * 28
VIDEO_MAX_PIXELS = 196 * 196
IMAGE_MIN_PIXELS = 256 * 256
IMAGE_MAX_PIXELS = 1024 * 1024
DEFAULT_MAX_NEW_TOKENS = 1024

SYSTEM_PROMPT = """You are a careful video annotation specialist.
Produce conservative, evidence-grounded annotations for fine-grained social video understanding.
Never answer a benchmark question and never output multiple-choice letters.
Use only observable video, audio, and node-labelled contact-sheet evidence.
Return one valid JSON object only, without Markdown."""

STRICT_RETRY_INSTRUCTIONS = """

STRICT RETRY FORMAT:
- The previous annotation attempt failed structural validation. Produce a fresh, concise annotation.
- `people`, `interactions`, and `intent_hypotheses` must always be JSON arrays, including when empty.
- Every `node_id`, interaction `subject`, and intent `person` must exactly match one of the allowed node IDs. Copy the ID exactly. Never invent aliases such as person_1.
- Each allowed person node may occur at most once in `people`.
- Every `start_ratio` and `end_ratio` must be a JSON number from 0.0 to 1.0, never a quoted string, percentage, timestamp, word, or range.
- For each person, include at most two emotion segments and two action segments.
- Include at most three interactions and two intent hypotheses.
- If evidence is insufficient, use an empty array rather than inventing an item.
- Keep every observable cue short. Return JSON only.
""".strip()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def video_has_audio(path: Path):
    try:
        container = av.open(str(path))
        try:
            return any(stream.type == "audio" for stream in container.streams)
        finally:
            container.close()
    except Exception:
        return False


def extract_json_object(text):
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        else:
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:index + 1])
                        return value if isinstance(value, dict) else None
                    except Exception:
                        return None
    return None


def valid_ratio(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= float(value) <= 1


def normalize_annotation(value, allowed_nodes):
    """Apply content-independent repairs to common JSON shape variations."""
    if not isinstance(value, dict):
        return value, []
    normalized = dict(value)
    actions = []

    people = normalized.get("people")
    if isinstance(people, dict):
        if "node_id" in people:
            normalized["people"] = [people]
            actions.append("people_single_object_to_list")
        elif people and all(isinstance(item, dict) for item in people.values()):
            converted = []
            for key, item in people.items():
                person = dict(item)
                person.setdefault("node_id", str(key))
                converted.append(person)
            normalized["people"] = converted
            actions.append("people_mapping_to_list")
        elif not people:
            normalized["people"] = []
            actions.append("people_empty_object_to_list")

    for field in ("interactions", "intent_hypotheses"):
        item = normalized.get(field)
        if isinstance(item, dict):
            normalized[field] = [] if not item else [item]
            actions.append(f"{field}_object_to_list")

    # Node spelling/case is not guessed. Only exact allowed IDs remain valid.
    return normalized, actions


def validate_annotation(value, allowed_nodes):
    errors = []
    if not isinstance(value, dict):
        return ["root_not_object"]
    for key in ("video_summary", "people", "interactions", "intent_hypotheses"):
        if key not in value:
            errors.append(f"missing_{key}")
    if not isinstance(value.get("people"), list):
        errors.append("people_not_list")
    else:
        seen = set()
        for index, person in enumerate(value["people"]):
            if not isinstance(person, dict):
                errors.append(f"people_{index}_not_object")
                continue
            node = str(person.get("node_id", ""))
            if node not in allowed_nodes:
                errors.append(f"people_{index}_unknown_node")
            if node in seen:
                errors.append(f"people_{index}_duplicate_node")
            seen.add(node)
            for field in ("emotion_segments", "action_segments"):
                segments = person.get(field)
                if not isinstance(segments, list):
                    errors.append(f"people_{index}_{field}_not_list")
                    continue
                for j, segment in enumerate(segments):
                    if not isinstance(segment, dict):
                        errors.append(f"people_{index}_{field}_{j}_not_object")
                        continue
                    start, end = segment.get("start_ratio"), segment.get("end_ratio")
                    if not valid_ratio(start) or not valid_ratio(end) or float(start) > float(end):
                        errors.append(f"people_{index}_{field}_{j}_invalid_time")
    for field in ("interactions", "intent_hypotheses"):
        items = value.get(field)
        if not isinstance(items, list):
            errors.append(f"{field}_not_list")
            continue
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"{field}_{index}_not_object")
                continue
            start, end = item.get("start_ratio"), item.get("end_ratio")
            if not valid_ratio(start) or not valid_ratio(end) or float(start) > float(end):
                errors.append(f"{field}_{index}_invalid_time")
            node_fields = ("subject",) if field == "interactions" else ("person",)
            for node_field in node_fields:
                if str(item.get(node_field, "")) not in allowed_nodes:
                    errors.append(f"{field}_{index}_unknown_{node_field}")
    return sorted(set(errors))


def build_messages(job, retry_strict=False):
    video = Path(job["video_path"])
    sheet = Path(job["contact_sheet_path"])
    if not video.is_file() or not sheet.is_file():
        raise RuntimeError(f"Missing media for {job['annotation_job_id']}")
    text = (
        job["annotation_prompt"]
        + (("\n" + STRICT_RETRY_INSTRUCTIONS) if retry_strict else "")
        + "\nAllowed person node IDs: " + json.dumps(job["track_nodes"], ensure_ascii=False)
        + "\nRequired JSON structure: "
        + json.dumps(job["required_output_schema"], ensure_ascii=False)
    )
    content = [
        {"type": "video", "video": str(video), "fps": VIDEO_FPS,
         "min_pixels": VIDEO_MIN_PIXELS, "max_pixels": VIDEO_MAX_PIXELS},
    ]
    has_audio = video_has_audio(video)
    if has_audio:
        content.append({"type": "audio", "audio": str(video)})
    content.extend([
        {"type": "image", "image": str(sheet),
         "min_pixels": IMAGE_MIN_PIXELS, "max_pixels": IMAGE_MAX_PIXELS},
        {"type": "text", "text": text},
    ])
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ], has_audio


def load_model(args):
    processor = Qwen2_5OmniProcessor.from_pretrained(str(args.model_path), local_files_only=True)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(args.model_path), torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa", local_files_only=True,
    )
    model.eval()
    return processor, model


def main(args):
    if args.split not in VALID_SPLITS:
        raise RuntimeError(f"Invalid split: {args.split}")
    manifest = args.package_root / f"s23b_{args.split}_annotation_manifest.jsonl"
    jobs = load_jsonl(manifest)
    if args.max_videos is not None:
        if args.max_videos <= 0:
            raise RuntimeError("--max_videos must be positive")
        jobs = jobs[:args.max_videos]
    expected_ids = {x["annotation_job_id"] for x in jobs}
    suffix = f"_{args.max_videos}" if args.max_videos is not None else ""
    output = args.output_root / f"{args.split}{suffix}.json"
    results = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    finished = {x["annotation_job_id"] for x in results}
    if len(finished) != len(results) or not finished <= expected_ids:
        raise RuntimeError("Existing output contains duplicate or unexpected IDs")

    print("=" * 108)
    print("S23C — FROZEN MULTIMODAL SEMANTIC ANNOTATION")
    print("Split:", args.split)
    print("Requested videos:", len(jobs))
    print("Resume results:", len(results))
    print("Benchmark question / answer / solution / options / prediction used: NO")
    processor, model = load_model(args)

    for index, job in enumerate(jobs, 1):
        job_id = job["annotation_job_id"]
        if job_id in finished:
            if index % 25 == 0:
                print(f"[{index:04d}/{len(jobs):04d}] SKIP")
            continue
        try:
            messages, has_audio = build_messages(job, retry_strict=args.retry_strict)
            audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
            prompt = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
            inputs = processor(
                text=prompt, audio=audios, images=images, videos=videos,
                return_tensors="pt", padding=True, use_audio_in_video=False,
            )
            inputs = inputs.to(model.device).to(model.dtype)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            token_ids = generated[0, inputs.input_ids.shape[1]:]
            raw = processor.decode(token_ids, skip_special_tokens=True).strip()
            parsed = extract_json_object(raw)
            parsed, normalization_actions = normalize_annotation(
                parsed, set(job["track_nodes"])
            )
            validation_errors = validate_annotation(parsed, set(job["track_nodes"])) if parsed else ["unparsed_json"]
            result = {
                "annotation_job_id": job_id,
                "split": args.split,
                "video_key": job["video_key"],
                "source_group": job["source_group"],
                "track_nodes": job["track_nodes"],
                "annotation": parsed,
                "json_parsed": parsed is not None,
                "schema_valid": not validation_errors,
                "validation_errors": validation_errors,
                "normalization_actions": normalization_actions,
                "raw_output": raw,
                "has_audio": has_audio,
                "protocol": {
                    "model_path": str(args.model_path),
                    "model_class": "Qwen2_5OmniThinkerForConditionalGeneration",
                    "adapter_used": False,
                    "video_fps": VIDEO_FPS,
                    "video_max_pixels": VIDEO_MAX_PIXELS,
                    "image_max_pixels": IMAGE_MAX_PIXELS,
                    "max_new_tokens": args.max_new_tokens,
                    "do_sample": False,
                    "retry_strict": args.retry_strict,
                    "benchmark_ground_truth_available": False,
                },
            }
            results.append(result)
            finished.add(job_id)
            atomic_json(output, results)
            print(f"[{index:04d}/{len(jobs):04d}] {job_id} | json={'YES' if parsed else 'NO'} | schema={'YES' if not validation_errors else 'NO'}")
            del messages, audios, images, videos, inputs, generated, token_ids
            gc.collect()
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as exc:
            gc.collect()
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA OOM at {job_id}; {len(results)} results are saved. Rerun the same command to resume."
            ) from exc

    if finished != expected_ids:
        raise RuntimeError("Final annotation IDs do not match requested IDs")
    parsed_count = sum(x["json_parsed"] for x in results)
    valid_count = sum(x["schema_valid"] for x in results)
    summary = {
        "status": "PASS",
        "split": args.split,
        "videos": len(results),
        "parsed_json": parsed_count,
        "schema_valid": valid_count,
        "error_types": dict(Counter(e for x in results for e in x["validation_errors"])),
        "manifest_sha256": sha256(manifest),
        "output_sha256": sha256(output),
        "benchmark_ground_truth_used": False,
        "benchmark_question_used": False,
        "labels_are_unverified_pseudo_annotations": True,
    }
    atomic_json(output.with_name(output.stem + "_summary.json"), summary)
    print("=" * 108)
    print("S23C ANNOTATION FINISHED")
    print("Split:", args.split)
    print("Videos:", len(results))
    print("Parsed JSON:", parsed_count)
    print("Schema valid:", valid_count)
    print("Output:", output.resolve())
    print("Benchmark GT used: NO")
    print("[PASS] Raw pseudo-annotations saved; verification is still required.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=sorted(VALID_SPLITS))
    parser.add_argument("--package_root", type=Path, default=PACKAGE_ROOT)
    parser.add_argument("--output_root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--model_path", type=Path, default=MODEL)
    parser.add_argument("--max_videos", type=int)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--retry_strict", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
