#!/usr/bin/env python3
"""S31D: Qwen3-VL annotation over frozen S31C temporal windows.

Each inference sees only one segment. Global S23B contact sheets and previous
segment predictions are never provided. Times come exclusively from S31C.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import re
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import transformers
from PIL import Image
from decord import VideoReader, cpu
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor


ROOT = _thg.ROOT
MODEL = _thg.VL
S23B_ROOT = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
S31B_CATALOG = (
    ROOT / "outputs/training/s31b_qwen3vl_positive_annotation_pilot_v1"
    / "s31b_frozen_label_catalog.json"
)
S31C_ROOT = ROOT / "outputs/training/s31c_fixed_window_manifest_v1/pilot_2"
OUTPUT_ROOT = ROOT / "outputs/training/s31d_qwen3vl_segment_annotation_v1"
SCHEMA_VERSION = "s31d_segment_annotation_v4"
ATTRIBUTE_TYPES = {
    "hair_color",
    "hair_style",
    "upper_clothing_color",
    "upper_clothing_type",
    "lower_clothing_color",
    "lower_clothing_type",
    "footwear",
    "accessory",
    "other_visible_attribute",
}
SEMANTIC_FIELDS = {
    "emotion_segments": "emotion_segment",
    "action_segments": "action_segment",
    "interactions": "interaction",
    "intent_hypotheses": "intent_hypothesis",
}

SYSTEM_PROMPT = """You are a conservative local video-segment annotator.
You see only one short temporal segment and a segment-local labelled contact sheet. Use only evidence
inside this segment. Audio is unavailable. Do not use knowledge from earlier or later segments. Node
IDs are tracker hypotheses; use only supplied visible node IDs. Omit uncertain claims rather than
guessing. Appearance attributes must be atomic: one item describes exactly one attribute type and one
value. Do not combine shirt, scarf, trousers, hair, or other attributes in one item. Every evidence
frame index must be selected from the supplied sampled frame indices. Every item must contain exactly
one best evidence frame. Never copy all sampled frames into an item. Keep the annotation compact and
obey all maximum item counts in the request. Return one complete JSON object only, with no analysis or
markdown. Always include annotation_limits; use an empty list when there is nothing to report."""


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_json_object(text: str) -> dict | None:
    value = str(text or "").strip()
    value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.I)
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    start = value.find("{")
    if start < 0:
        return None
    depth, quoted, escaped = 0, False, False
    for index in range(start, len(value)):
        char = value[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        else:
            if char == '"':
                quoted = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(value[start:index + 1])
                        return parsed if isinstance(parsed, dict) else None
                    except Exception:
                        return None
    return None


def dataset_for_job(job: dict) -> str:
    found = set()
    for source_id in job.get("source_sample_ids", []):
        value = str(source_id).lower()
        if value.startswith("social_iq") or value.startswith("social-iq"):
            found.add("social_iq")
        elif value.startswith("mer24"):
            found.add("mer24")
    if len(found) != 1:
        raise RuntimeError(f"Cannot infer dataset for {job.get('annotation_job_id')}")
    return next(iter(found))


def validate_catalog(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("frozen") is not True or not isinstance(value.get("datasets"), dict):
        raise RuntimeError("Invalid or unfrozen S31B label catalogue")
    return value


def policies_for_job(catalogue: dict, job: dict) -> dict[str, dict]:
    policies = json.loads(
        json.dumps(catalogue["datasets"][dataset_for_job(job)], ensure_ascii=False)
    )
    for claim_type, policy in policies.items():
        if policy.get("mode") != "per_sample_closed_set":
            continue
        by_sample = policy.pop("labels_by_sample_id")
        labels, matched = [], []
        for source_id in job.get("source_sample_ids", []):
            source_id = str(source_id)
            if source_id not in by_sample:
                continue
            matched.append(source_id)
            for label in by_sample[source_id]:
                if label not in labels:
                    labels.append(label)
        if not labels:
            raise RuntimeError(f"No sample labels for {job['annotation_job_id']}")
        policy["mode"] = "closed_set"
        policy["labels"] = labels
        policy["source_sample_ids"] = matched
    return policies


def observation_map(track_data: dict) -> tuple[dict[str, dict[int, list]], int]:
    tracks = {}
    for node in track_data.get("nodes", []):
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("node_id", "")).strip()
        trajectory = node.get("trajectory")
        if not node_id or not isinstance(trajectory, list):
            continue
        observations = {}
        for item in trajectory:
            if not isinstance(item, dict) or not isinstance(item.get("frame"), int):
                continue
            bbox = item.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                observations[int(item["frame"])] = [float(v) for v in bbox]
        if observations:
            tracks[node_id] = observations
    if not tracks:
        return {}, 0
    return tracks, max(frame for observations in tracks.values() for frame in observations)


def closest_local_box(
    track_index: int,
    observations: dict[int, list],
    tolerance: int,
) -> list | None:
    if not observations:
        return None
    key = min(observations, key=lambda frame: abs(frame - track_index))
    return observations[key] if abs(key - track_index) <= tolerance else None


def read_segment_frames(segment: dict) -> tuple[np.ndarray, float, int]:
    reader = VideoReader(str(segment["video_path"]), ctx=cpu(0), num_threads=1)
    total_frames = len(reader)
    fps = float(reader.get_avg_fps())
    indices = [int(value) for value in segment["sampled_frame_indices"]]
    if not indices or min(indices) < 0 or max(indices) >= total_frames:
        raise RuntimeError(f"Invalid sampled indices for {segment['segment_id']}")
    frames = reader.get_batch(indices).asnumpy()
    return frames, fps, total_frames


def render_local_sheet(
    segment: dict,
    raw_frames: np.ndarray,
    track_data: dict,
    source_video_total_frames: int,
    output_dir: Path,
    tolerance: int,
) -> tuple[Path, list[str]]:
    tracks, track_max = observation_map(track_data)
    if not tracks:
        raise RuntimeError(f"No person trajectories for {segment['segment_id']}")
    if source_video_total_frames <= 0:
        raise RuntimeError(f"Invalid source video frame count for {segment['segment_id']}")
    meta = track_data.get("video_meta") if isinstance(track_data.get("video_meta"), dict) else {}
    panels, visible_nodes = [], set()
    raw_indices = [int(value) for value in segment["sampled_frame_indices"]]
    seconds = [float(value) for value in segment["sampled_frame_seconds"]]
    for frame_rgb, raw_index, timestamp in zip(raw_frames, raw_indices, seconds):
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        height, width = frame.shape[:2]
        source_width = float(meta.get("width", width) or width)
        source_height = float(meta.get("height", height) or height)
        sx, sy = width / source_width, height / source_height
        track_index = min(
            track_max,
            max(
                0,
                round(
                    raw_index
                    / max(1, source_video_total_frames - 1)
                    * track_max
                ),
            ),
        )
        for node_id, observations in sorted(tracks.items()):
            bbox = closest_local_box(track_index, observations, tolerance)
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            x1, x2 = int(round(x1 * sx)), int(round(x2 * sx))
            y1, y2 = int(round(y1 * sy)), int(round(y2 * sy))
            x1, x2 = sorted((max(0, min(width - 1, x1)), max(0, min(width - 1, x2))))
            y1, y2 = sorted((max(0, min(height - 1, y1)), max(0, min(height - 1, y2))))
            seed = int(hashlib.sha256(node_id.encode()).hexdigest()[:6], 16)
            color = (64 + seed % 160, 64 + (seed >> 8) % 160, 64 + (seed >> 16) % 160)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                frame, node_id, (x1, max(24, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2, cv2.LINE_AA,
            )
            visible_nodes.add(node_id)
        cv2.putText(
            frame, f"frame={raw_index} t={timestamp:.2f}s", (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
        )
        target_width = 320
        target_height = max(1, round(height * target_width / width))
        panels.append(cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA))
    columns = 4
    while len(panels) % columns:
        panels.append(np.zeros_like(panels[-1]))
    rows = [np.hstack(panels[index:index + columns]) for index in range(0, len(panels), columns)]
    sheet = np.vstack(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{segment['segment_id'].replace(':', '__')}.jpg"
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"Failed to write {path}")
    return path, sorted(visible_nodes)


def output_schema() -> dict:
    return {
        "segment_id": "exact supplied segment ID",
        "visible_people": [{
            "node_id": "supplied visible node ID",
            "identity_confidence": "high, medium or low",
            "evidence_frame_indices": [0],
        }],
        "visible_attributes": [{
            "node_id": "supplied visible node ID",
            "attribute_type": sorted(ATTRIBUTE_TYPES),
            "attribute_value": "one atomic visible value",
            "evidence_frame_indices": [0],
            "confidence": "high, medium or low",
        }],
        "emotion_segments": [{
            "node_id": "supplied visible node ID", "core_label": "allowed label or null",
            "free_description": "brief visible affect cues", "evidence_frame_indices": [0],
            "confidence": "high, medium or low",
        }],
        "action_segments": [{
            "node_id": "supplied visible node ID", "core_label": "allowed label or null",
            "free_description": "one observable action", "evidence_frame_indices": [0],
            "confidence": "high, medium or low",
        }],
        "interactions": [{
            "subject_node_id": "supplied visible node ID",
            "object_node_id": "different supplied visible node ID",
            "core_label": "allowed label or null", "free_description": "one interaction",
            "evidence_frame_indices": [0], "confidence": "high, medium or low",
        }],
        "intent_hypotheses": [{
            "node_id": "supplied visible node ID", "core_label": "allowed label or null",
            "free_description": "conservative visual hypothesis", "evidence_frame_indices": [0],
            "confidence": "medium or low",
        }],
        "annotation_limits": ["uncertain or invisible details"],
    }


def build_messages(
    segment: dict,
    visible_nodes: list[str],
    policies: dict[str, dict],
    local_sheet: Path,
) -> list[dict]:
    request = {
        "segment_id": segment["segment_id"],
        "segment_start_seconds": segment["start_seconds"],
        "segment_end_seconds": segment["end_seconds"],
        "sampled_frame_indices": segment["sampled_frame_indices"],
        "visible_candidate_node_ids": visible_nodes,
        "semantic_policies": policies,
        "required_output_schema": output_schema(),
        "rules": [
            "Return empty lists when evidence is insufficient.",
            "Do not estimate start or end times; the supplied segment defines time.",
            "Use only evidence_frame_indices from sampled_frame_indices.",
            "CRITICAL: every item must contain exactly one best evidence frame index.",
            "Never copy the full sampled_frame_indices list into an annotation item.",
            "For free_description policy set core_label to null.",
            "For closed_set policy choose exactly one supplied core label.",
            "Each visible attribute item contains one attribute type and one value only.",
            "Prefer at most 4 visible attributes per person; retain only clearly visible attributes.",
            "Maximum emotion items: 1 per visible person.",
            "Maximum action items: 2 per visible person.",
            "Maximum interaction items: 2 for the entire segment.",
            "Maximum intent items: 1 per visible person, and omit weak intent guesses.",
            "Keep each free_description under 18 words.",
            "Always return annotation_limits as a JSON list; return [] when empty.",
            "Do not infer speech content because audio is unavailable.",
        ],
    }
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "video", "video": str(segment["video_path"])},
            {"type": "image", "image": str(local_sheet)},
            {"type": "text", "text": json.dumps(request, ensure_ascii=False)},
        ]},
    ]


def prepare_inputs(
    processor,
    messages: list[dict],
    raw_frames: np.ndarray,
    segment: dict,
    source_fps: float,
    total_frames: int,
    local_sheet: Path,
):
    video_tensor = torch.from_numpy(raw_frames).permute(0, 3, 1, 2).contiguous()
    metadata = {
        "fps": source_fps,
        "frames_indices": [int(value) for value in segment["sampled_frame_indices"]],
        "total_num_frames": total_frames,
        "video_backend": "decord_s31d",
    }
    image = Image.open(local_sheet).convert("RGB")
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text], images=[image], videos=[video_tensor], video_metadata=[metadata],
        do_sample_frames=False, padding=True, return_tensors="pt",
    )
    return inputs, video_tensor, metadata, image


def evidence_valid(item: dict, allowed_frames: set[int]) -> bool:
    evidence = item.get("evidence_frame_indices")
    return (
        isinstance(evidence, list)
        and bool(evidence)
        and len(evidence) == 1
        and all(isinstance(value, int) and value in allowed_frames for value in evidence)
    )


def validate_annotation(
    value: Any,
    segment: dict,
    visible_nodes: list[str],
    policies: dict[str, dict],
) -> list[str]:
    if not isinstance(value, dict):
        return ["root_not_object"]
    errors = []
    nodes, frames = set(visible_nodes), set(int(x) for x in segment["sampled_frame_indices"])
    if value.get("segment_id") != segment["segment_id"]:
        errors.append("segment_id_mismatch")
    people = value.get("visible_people")
    if not isinstance(people, list):
        errors.append("visible_people_not_list")
    else:
        for index, item in enumerate(people):
            if not isinstance(item, dict) or item.get("node_id") not in nodes:
                errors.append(f"visible_people_{index}_invalid_node")
            elif not evidence_valid(item, frames):
                errors.append(f"visible_people_{index}_invalid_evidence")
    attributes = value.get("visible_attributes")
    if not isinstance(attributes, list):
        errors.append("visible_attributes_not_list")
    else:
        for index, item in enumerate(attributes):
            prefix = f"visible_attributes_{index}"
            if not isinstance(item, dict):
                errors.append(prefix + "_not_object")
                continue
            if item.get("node_id") not in nodes:
                errors.append(prefix + "_invalid_node")
            if item.get("attribute_type") not in ATTRIBUTE_TYPES:
                errors.append(prefix + "_invalid_attribute_type")
            if not str(item.get("attribute_value", "")).strip():
                errors.append(prefix + "_empty_attribute_value")
            if not evidence_valid(item, frames):
                errors.append(prefix + "_invalid_evidence")
            if item.get("confidence") not in {"high", "medium", "low"}:
                errors.append(prefix + "_invalid_confidence")
    for field, claim_type in SEMANTIC_FIELDS.items():
        items = value.get(field)
        if not isinstance(items, list):
            errors.append(field + "_not_list")
            continue
        policy = policies[claim_type]
        for index, item in enumerate(items):
            prefix = f"{field}_{index}"
            if not isinstance(item, dict):
                errors.append(prefix + "_not_object")
                continue
            if field == "interactions":
                subject, obj = item.get("subject_node_id"), item.get("object_node_id")
                if subject not in nodes or obj not in nodes:
                    errors.append(prefix + "_invalid_node")
                if subject == obj:
                    errors.append(prefix + "_self_interaction")
            elif item.get("node_id") not in nodes:
                errors.append(prefix + "_invalid_node")
            if policy["mode"] == "closed_set":
                if item.get("core_label") not in policy["labels"]:
                    errors.append(prefix + "_label_outside_catalogue")
            else:
                if item.get("core_label") is not None:
                    errors.append(prefix + "_free_mode_core_label_not_null")
                if not str(item.get("free_description", "")).strip():
                    errors.append(prefix + "_empty_free_description")
            if not evidence_valid(item, frames):
                errors.append(prefix + "_invalid_evidence")
            if item.get("confidence") not in {"high", "medium", "low"}:
                errors.append(prefix + "_invalid_confidence")
        if field in {"emotion_segments", "intent_hypotheses"}:
            counts = Counter(
                item.get("node_id") for item in items if isinstance(item, dict)
            )
            if any(count > 1 for count in counts.values()):
                errors.append(field + "_exceeds_per_person_limit")
        elif field == "action_segments":
            counts = Counter(
                item.get("node_id") for item in items if isinstance(item, dict)
            )
            if any(count > 2 for count in counts.values()):
                errors.append(field + "_exceeds_per_person_limit")
        elif field == "interactions" and len(items) > 2:
            errors.append("interactions_exceed_segment_limit")
    if not isinstance(value.get("annotation_limits"), list):
        errors.append("annotation_limits_not_list")
    return sorted(set(errors))


def write_review_csv(path: Path, records: list[dict]) -> None:
    fields = [
        "segment_id", "dataset", "video_key", "start_seconds", "end_seconds",
        "local_sheet_path", "schema_valid", "node_binding_correct", "attributes_correct",
        "events_correct", "accept", "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({
                "segment_id": row["segment_id"], "dataset": row["dataset"],
                "video_key": row["video_key"], "start_seconds": row["start_seconds"],
                "end_seconds": row["end_seconds"], "local_sheet_path": row["local_sheet_path"],
                "schema_valid": "YES" if row["schema_valid"] else "NO",
                "node_binding_correct": "", "attributes_correct": "",
                "events_correct": "", "accept": "", "notes": "",
            })


def main(args: argparse.Namespace) -> None:
    segment_path = args.s31c_root / "s31c_segment_manifest.jsonl"
    protocol_path = args.s31c_root / "s31c_protocol_and_freeze.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "PASS" or sha256(segment_path) != protocol.get("segment_manifest_sha256"):
        raise RuntimeError("S31C manifest freeze verification failed")
    segments = load_jsonl(segment_path)
    if args.max_segments is not None:
        segments = segments[:args.max_segments]
    packages = {
        row["annotation_job_id"]: row
        for row in load_jsonl(S23B_ROOT / "s23b_development_annotation_manifest.jsonl")
    }
    catalogue = validate_catalog(args.label_catalog)
    output_dir = args.output_root / (
        f"smoke_{len(segments)}" if args.max_segments is not None else "formal_pilot_2"
    )
    sheet_dir = output_dir / "local_contact_sheets"
    output_path = output_dir / "s31d_segment_annotations.json"
    run_protocol_path = output_dir / "s31d_protocol.json"
    prepared = []
    for segment in segments:
        job = packages[segment["annotation_job_id"]]
        track_data = json.loads(Path(job["track_path"]).read_text(encoding="utf-8"))
        raw_frames, fps, total_frames = read_segment_frames(segment)
        local_sheet, visible_nodes = render_local_sheet(
            segment,
            raw_frames,
            track_data,
            total_frames,
            sheet_dir,
            args.track_gap_tolerance,
        )
        prepared.append((segment, job, track_data, raw_frames, fps, total_frames, local_sheet, visible_nodes))
    run_protocol = {
        "stage": "S31D", "schema_version": SCHEMA_VERSION,
        "s31c_manifest": str(segment_path), "s31c_manifest_sha256": sha256(segment_path),
        "segments": len(segments), "track_gap_tolerance": args.track_gap_tolerance,
        "track_frame_mapping": (
            "round(raw_video_frame/(raw_video_total_frames-1)*track_max_frame)"
        ),
        "track_video_meta_total_frames_used_as_raw_total": False,
        "global_contact_sheet_used": False, "previous_segment_predictions_used": False,
        "audio_used": False, "final_test_loaded": False,
        "benchmark_correct_answers_used": False,
        "track_files_contain_benchmark_fields_but_only_nodes_and_video_meta_accessed": True,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "cuda": torch.version.cuda,
        },
    }
    atomic_json(run_protocol_path, run_protocol)
    print("S31D QWEN3-VL SEGMENT ANNOTATION")
    print("=" * 108)
    print("Segments:", len(segments))
    print("Datasets:", dict(Counter(segment["dataset"] for segment in segments)))
    print("Global contact sheet used: NO")
    print("Previous segment predictions used: NO")
    print("Local sheets built:", len(prepared))
    if args.preflight_only:
        print("Model loaded: NO")
        print("FINAL_AUDIT: PASS")
        return
    existing = []
    if output_path.is_file():
        value = json.loads(output_path.read_text(encoding="utf-8"))
        existing = value if isinstance(value, list) else []
    by_id = {row.get("segment_id"): row for row in existing}
    pending = [
        item for item in prepared
        if not (
            by_id.get(item[0]["segment_id"], {}).get("schema_valid")
            and by_id[item[0]["segment_id"]].get("schema_version") == SCHEMA_VERSION
        )
    ]
    if not pending:
        records = [by_id[segment["segment_id"]] for segment in segments]
        write_review_csv(output_dir / "s31d_human_review.csv", records)
        print("All segment results resumed; model loaded: NO")
        print("FINAL_AUDIT: PASS")
        return
    processor = Qwen3VLProcessor.from_pretrained(str(args.model_path), local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model_path), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="auto",
    ).eval()
    for index, item in enumerate(prepared, 1):
        segment, job, _, raw_frames, fps, total_frames, local_sheet, visible_nodes = item
        segment_id = segment["segment_id"]
        if (
            by_id.get(segment_id, {}).get("schema_valid")
            and by_id[segment_id].get("schema_version") == SCHEMA_VERSION
        ):
            print(f"[{index:03d}/{len(prepared):03d}] {segment_id} | RESUME")
            continue
        policies = policies_for_job(catalogue, job)
        messages = build_messages(segment, visible_nodes, policies, local_sheet)
        inputs, video_tensor, metadata, image = prepare_inputs(
            processor, messages, raw_frames, segment, fps, total_frames, local_sheet
        )
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False, use_cache=True,
            )
        trimmed = generated[:, inputs.input_ids.shape[1]:]
        raw = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        annotation = extract_json_object(raw)
        format_repairs = []
        if isinstance(annotation, dict) and "annotation_limits" not in annotation:
            annotation["annotation_limits"] = []
            format_repairs.append("missing_annotation_limits_to_empty_list")
        errors = validate_annotation(annotation, segment, visible_nodes, policies)
        record = {
            "segment_id": segment_id, "schema_version": SCHEMA_VERSION,
            "annotation_job_id": segment["annotation_job_id"],
            "dataset": segment["dataset"], "video_key": segment["video_key"],
            "start_seconds": segment["start_seconds"], "end_seconds": segment["end_seconds"],
            "start_frame": segment["start_frame"], "end_frame": segment["end_frame"],
            "sampled_frame_indices": segment["sampled_frame_indices"],
            "visible_candidate_node_ids": visible_nodes,
            "local_sheet_path": str(local_sheet),
            "annotation": annotation, "raw_output": raw,
            "schema_valid": not errors, "validation_errors": errors,
            "format_repair_actions": format_repairs,
            "audio_used": False, "human_review_status": "pending",
        }
        by_id[segment_id] = record
        ordered = [by_id[s["segment_id"]] for s in segments if s["segment_id"] in by_id]
        atomic_json(output_path, ordered)
        print(f"[{index:03d}/{len(prepared):03d}] {segment_id} | schema={'YES' if not errors else 'NO'}")
        del messages, inputs, generated, trimmed, video_tensor, image
        gc.collect()
        torch.cuda.empty_cache()
    records = [by_id[segment["segment_id"]] for segment in segments]
    write_review_csv(output_dir / "s31d_human_review.csv", records)
    valid = sum(bool(row.get("schema_valid")) for row in records)
    print("=" * 108)
    print("Schema valid:", valid, "/", len(records))
    print("Output:", output_path)
    print("Human review completed: NO")
    print("FINAL_AUDIT:", "PASS" if valid == len(records) else "FAIL")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=Path, default=MODEL)
    parser.add_argument("--s31c_root", type=Path, default=S31C_ROOT)
    parser.add_argument("--label_catalog", type=Path, default=S31B_CATALOG)
    parser.add_argument("--output_root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--max_segments", type=int)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--track_gap_tolerance", type=int, default=1)
    parser.add_argument("--preflight_only", action="store_true")
    args = parser.parse_args()
    if args.max_segments is not None and not 1 <= args.max_segments <= 20:
        parser.error("--max_segments must be between 1 and 20")
    if args.max_new_tokens <= 0 or args.track_gap_tolerance < 0:
        parser.error("invalid generation or tracking parameters")
    return args


if __name__ == "__main__":
    main(parse_args())
