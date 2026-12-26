#!/usr/bin/env python3
"""S05: answer-free Qwen3-VL annotation for NExT-QA test videos."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from qwen_vl_utils import process_vision_info
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor


ROOT = _thg.ROOT
TRAINING_SCRIPTS = ROOT / "scripts/training"
if str(TRAINING_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(TRAINING_SCRIPTS))

import S31F_run_qwen3vl_positive_annotation_train as s31f


MODEL = _thg.VL

DEFAULT_MANIFEST = (
    ROOT
    / "outputs/nextqa/"
      "s04_positive_annotation_test_1000/"
      "s04_nextqa_annotation_manifest.jsonl"
)

DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "outputs/nextqa/"
      "s05_qwen3vl_annotation_test_1000"
)

EXPECTED_JOBS = 1000
REQUESTED_VIDEO_FPS = s31f.REQUESTED_VIDEO_FPS

SCHEMA_VERSION = "s05_nextqa_positive_temporal_v1"
VALIDATION_VERSION = "s05_validation_v1_conservative_filters"

CLAIM_TYPES = (
    "visible_attribute",
    "emotion_segment",
    "action_segment",
    "interaction",
    "intent_hypothesis",
)

FORBIDDEN_KEYS = {
    "question",
    "questions",
    "problem",
    "options",
    "answer",
    "answers",
    "final_answer",
    "solution",
    "solutions",
    "correctness",
    "prediction",
    "predictions",
    "prediction_set",
    "target",
    "target_answer",
    "ground_truth",
    "benchmark_ground_truth",
    "clean_list",
    "evaluation_metadata",
}

SYSTEM_PROMPT = """You are a conservative video scene-graph annotator.
Use only visible evidence from the video and labelled contact sheet. Audio is unavailable.
Candidate node IDs are incomplete hypotheses from an upstream tracker, not guaranteed identities.
Reuse a candidate ID only when its binding is visually clear. If an additional human is clearly
visible, declare one new neutral person_N ID in people and use it consistently. Never put an animal
or object in people. Never infer gender, name, relationship, occupation, emotion, action,
interaction, or intent without observable evidence. Never create self-interactions. If identity
binding is ambiguous, mark identity_status as uncertain and omit claims requiring that binding.
All semantic fields use free descriptions: set core_label to null and describe only visibly
supported evidence. Normalized time is video progress from 0.0 to 1.0, not seconds. Use short,
evidence-supported intervals. Return exactly one JSON object and no markdown."""


def recursive_forbidden_keys(value: Any) -> list[str]:
    found = set()

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                normalized = str(key).strip().lower()
                if normalized in FORBIDDEN_KEYS:
                    found.add(normalized)
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    return sorted(found)


def normalize_source(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "").replace("_", "")
    if text in {"nextqa", "nextq"}:
        return "NExT-QA"
    raise RuntimeError(f"Unsupported NExT-QA source: {value!r}")


def dataset_for_job(job: dict) -> str:
    for key in ("source_group", "source", "dataset"):
        value = job.get(key)
        if str(value or "").strip():
            return normalize_source(value)
    raise RuntimeError(
        f"Missing source for {job.get('annotation_job_id')}"
    )


def free_policies() -> dict[str, dict]:
    return {
        claim_type: {
            "mode": "free_description",
            "labels": [],
        }
        for claim_type in CLAIM_TYPES
    }


def validate_job(job: dict) -> list[str]:
    errors = []

    forbidden = recursive_forbidden_keys(job)
    if forbidden:
        errors.append("forbidden_keys:" + ",".join(forbidden))

    job_id = str(job.get("annotation_job_id", "")).strip()
    if not job_id:
        errors.append("missing_annotation_job_id")

    video_path = Path(str(job.get("video_path", "")))
    if not video_path.is_file():
        errors.append("video_missing")

    contact_sheet = Path(str(job.get("contact_sheet_path", "")))
    if not contact_sheet.is_file():
        errors.append("contact_sheet_missing")

    nodes = s31f.candidate_nodes(job)
    if not nodes:
        errors.append("no_candidate_nodes")

    try:
        dataset_for_job(job)
    except Exception as error:
        errors.append("invalid_source:" + str(error))

    return errors


def build_messages(job: dict) -> list[dict]:
    policies = free_policies()

    request = {
        "annotation_job_id": str(job["annotation_job_id"]),
        "dataset": dataset_for_job(job),
        "candidate_node_ids": s31f.candidate_nodes(job),
        "semantic_policies": policies,
        "required_output_schema": s31f.output_schema(),
        "rules": [
            "Annotate positive, visibly supported facts only.",
            "The benchmark question and answer candidates are unavailable.",
            "Do not infer the benchmark task from the video.",
            "Empty lists are valid when evidence is insufficient.",
            "Do not force an item for every claim type or every node.",
            "Candidate node IDs are hints and are not a closed-world inventory.",
            "Every used node ID must be declared exactly once in people.",
            "A clearly visible additional human may use a neutral person_N ID.",
            "Declare at most five additional human IDs beyond the candidate IDs.",
            "Do not invent a new ID for a person already represented by an existing node.",
            "Do not duplicate people entries or repeat near-identical visual descriptions.",
            "If identity is uncertain, omit the person rather than generating many IDs.",
            "Keep the people list concise and finish the complete JSON object.",
            "Never declare an animal or object in people.",
            "For every semantic claim, core_label must be null.",
            "Write the claim only in free_description.",
            "Use at most three items in each semantic claim list.",
            "Do not repeat overlapping or near-duplicate claims.",
            "Keep each free_description within 25 English words.",
            "Use one to three decisive evidence_ratios per claim.",
            "Evidence ratios are normalized video positions from 0.0 to 1.0.",
            "Every semantic claim requires start_ratio and end_ratio.",
            "Detect shot changes before assigning visible attributes.",
            "Do not carry appearance attributes across a shot boundary without renewed evidence.",
            "Do not use audio or claim to have heard speech.",
            "Return exactly one complete JSON object.",
        ],
    }

    content = [
        {
            "type": "video",
            "video": str(job["video_path"]),
            "fps": REQUESTED_VIDEO_FPS,
        },
        {
            "type": "image",
            "image": str(job["contact_sheet_path"]),
        },
        {
            "type": "text",
            "text": json.dumps(request, ensure_ascii=False),
        },
    ]

    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": content,
        },
    ]


def prepare_processor_inputs(processor, job: dict):
    messages = build_messages(job)

    image_inputs, video_pairs, video_kwargs = process_vision_info(
        messages,
        return_video_kwargs=True,
        return_video_metadata=True,
        image_patch_size=16,
    )

    if not isinstance(video_pairs, list) or len(video_pairs) != 1:
        count = None if video_pairs is None else len(video_pairs)
        raise RuntimeError(
            f"S05 requires exactly one decoded video, got {count}"
        )

    video_inputs = []
    video_metadata = []

    for index, pair in enumerate(video_pairs):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise RuntimeError(
                f"Video item {index} is not a frames/metadata tuple"
            )
        frames, metadata = pair
        video_inputs.append(frames)
        video_metadata.append(metadata)

    video_kwargs["video_metadata"] = video_metadata

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    )

    return (
        messages,
        image_inputs,
        video_inputs,
        video_kwargs,
        inputs,
    )


def ordered_records(selected: list[dict], by_id: dict[str, dict]) -> list[dict]:
    return [
        by_id[str(job["annotation_job_id"])]
        for job in selected
        if str(job["annotation_job_id"]) in by_id
    ]


def run(args: argparse.Namespace) -> None:
    rows = s31f.load_jsonl(args.manifest)

    if len(rows) != EXPECTED_JOBS:
        raise RuntimeError(
            f"Expected {EXPECTED_JOBS} S04 jobs, found {len(rows)}"
        )

    job_ids = [
        str(row.get("annotation_job_id", "")).strip()
        for row in rows
    ]
    if len(job_ids) != len(set(job_ids)):
        raise RuntimeError("Duplicate S04 annotation_job_id")

    invalid = []
    for row in rows:
        errors = validate_job(row)
        if errors:
            invalid.append({
                "annotation_job_id": row.get("annotation_job_id"),
                "errors": errors,
            })

    if invalid:
        raise RuntimeError(
            f"Invalid S31P jobs: {invalid[:5]}"
        )

    selected = rows[:args.max_videos]

    output_dir = args.output_root / args.run_name
    output_path = output_dir / "s05_qwen3vl_annotations.json"
    review_path = output_dir / "s05_human_review.csv"
    protocol_path = output_dir / "s05_protocol.json"

    protocol = {
        "stage": "S05",
        "status": "FROZEN_INPUT",
        "model": str(args.model_path),
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": s31f.sha256(args.manifest),
        "manifest_jobs": len(rows),
        "selected_jobs": len(selected),
        "selection_rule": "first_N_in_frozen_S31P_manifest_order",
        "selected_annotation_job_ids": [
            row["annotation_job_id"] for row in selected
        ],
        "source_counts": dict(Counter(
            dataset_for_job(row) for row in selected
        )),
        "schema_version": SCHEMA_VERSION,
        "validation_version": VALIDATION_VERSION,
        "semantic_policy": "free_description_for_all_claim_types",
        "candidate_nodes_are_closed_world": False,
        "benchmark_questions_used": False,
        "benchmark_options_used": False,
        "benchmark_answers_used": False,
        "benchmark_ground_truth_used": False,
        "historical_predictions_used": False,
        "audio_used": False,
        "model_loaded": not (
            args.preflight_only or args.media_preflight_only
        ),
        "requested_video_fps": REQUESTED_VIDEO_FPS,
        "environment": s31f.environment_record(),
    }
    s31f.atomic_json(protocol_path, protocol)

    print("=" * 108)
    print("S05 NEXTQA POSITIVE VIDEO ANNOTATION")
    print("=" * 108)
    print("Manifest jobs:", len(rows))
    print("Selected videos:", len(selected))
    print("Sources:", protocol["source_counts"])
    print("Benchmark questions used: NO")
    print("Benchmark options used: NO")
    print("Benchmark answers used: NO")
    print("Historical predictions used: NO")
    print("Audio used: NO")

    if args.preflight_only:
        print("Model loaded: NO")
        print("Protocol:", protocol_path)
        print("FINAL_AUDIT: PASS")
        return

    processor = Qwen3VLProcessor.from_pretrained(
        str(args.model_path),
        local_files_only=True,
    )

    if args.media_preflight_only:
        job = selected[0]
        prepared = prepare_processor_inputs(processor, job)
        _, image_inputs, video_inputs, video_kwargs, inputs = prepared

        metadata = video_kwargs["video_metadata"][0]
        print("Media processor: PASS")
        print("Media job:", job["annotation_job_id"])
        print("Images:", len(image_inputs))
        print("Decoded videos:", len(video_inputs))
        print("Decoded video shape:", tuple(video_inputs[0].shape))
        print("Metadata keys:", sorted(metadata))
        print("Processor input keys:", sorted(inputs.keys()))
        print("Model loaded: NO")
        print("FINAL_AUDIT: PASS")
        return

    existing = []
    if output_path.is_file():
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise RuntimeError("Existing S05 output is not a list")
        existing = loaded

    by_id = {
        str(record.get("annotation_job_id")): record
        for record in existing
        if isinstance(record, dict)
    }

    policies = free_policies()
    revalidated = 0

    for job in selected:
        job_id = str(job["annotation_job_id"])
        saved = by_id.get(job_id)
        if not isinstance(saved, dict):
            continue

        annotation, repairs, filters = s31f.normalize_annotation(
            saved.get("annotation"),
            policies,
        )
        errors = s31f.validate_annotation(annotation, policies)

        saved["annotation"] = annotation
        saved["schema_valid"] = not errors
        saved["validation_errors"] = errors
        saved["validation_version"] = VALIDATION_VERSION

        prior_repairs = saved.get("format_repair_actions")
        if not isinstance(prior_repairs, list):
            prior_repairs = []
        saved["format_repair_actions"] = list(dict.fromkeys(
            prior_repairs + repairs
        ))

        prior_filters = saved.get("conservative_filter_actions")
        if not isinstance(prior_filters, list):
            prior_filters = []
        saved["conservative_filter_actions"] = list(dict.fromkeys(
            prior_filters + filters
        ))

        revalidated += 1

    if revalidated:
        s31f.atomic_json(
            output_path,
            ordered_records(selected, by_id),
        )
        print("Existing records revalidated:", revalidated)

    pending = []
    for job in selected:
        job_id = str(job["annotation_job_id"])
        saved = by_id.get(job_id)
        if not (
            isinstance(saved, dict)
            and saved.get("schema_valid")
            and saved.get("schema_version") == SCHEMA_VERSION
        ):
            pending.append(job)

    if not pending:
        records = ordered_records(selected, by_id)
        s31f.write_review_csv(review_path, records)
        print("All selected records already valid:", len(records))
        print("Model loaded: NO")
        print("Output:", output_path)
        print("FINAL_AUDIT: PASS")
        return

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    ).eval()

    for index, job in enumerate(selected, 1):
        job_id = str(job["annotation_job_id"])
        saved = by_id.get(job_id)

        if (
            isinstance(saved, dict)
            and saved.get("schema_valid")
            and saved.get("schema_version") == SCHEMA_VERSION
        ):
            print(
                f"[{index:03d}/{len(selected):03d}] "
                f"{job_id} | RESUME"
            )
            continue

        prepared = prepare_processor_inputs(processor, job)
        messages, image_inputs, video_inputs, video_kwargs, inputs = prepared
        inputs = inputs.to(model.device)

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

        trimmed = generated[:, inputs.input_ids.shape[1]:]
        raw = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        annotation = s31f.extract_json_object(raw)
        annotation, repairs, filters = s31f.normalize_annotation(
            annotation,
            policies,
        )
        errors = s31f.validate_annotation(annotation, policies)

        metadata = video_kwargs["video_metadata"][0]
        frame_indices = metadata.get("frames_indices", [])
        if hasattr(frame_indices, "tolist"):
            frame_indices = frame_indices.tolist()
        frame_indices = [int(value) for value in frame_indices]

        policy_hash = hashlib.sha256(
            json.dumps(
                policies,
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        record = {
            "annotation_job_id": job_id,
            "video_key": job.get("video_key"),
            "source_group": dataset_for_job(job),
            "dataset": dataset_for_job(job),
            "candidate_nodes": s31f.candidate_nodes(job),
            "sample_count": len(job.get("sample_ids", [])),
            "semantic_policy_sha256": policy_hash,
            "schema_version": SCHEMA_VERSION,
            "media_provenance": {
                "routing": (
                    "decoded_frames_and_metadata_passed_separately"
                ),
                "requested_fps": REQUESTED_VIDEO_FPS,
                "source_fps": float(metadata["fps"]),
                "source_total_num_frames": int(
                    metadata["total_num_frames"]
                ),
                "sampled_frame_count": int(video_inputs[0].shape[0]),
                "first_sampled_frame_index": (
                    frame_indices[0] if frame_indices else None
                ),
                "last_sampled_frame_index": (
                    frame_indices[-1] if frame_indices else None
                ),
            },
            "annotation": annotation,
            "raw_output": raw,
            "schema_valid": not errors,
            "validation_errors": errors,
            "validation_version": VALIDATION_VERSION,
            "format_repair_actions": repairs,
            "conservative_filter_actions": filters,
            "audio_used": False,
            "benchmark_questions_used": False,
            "benchmark_options_used": False,
            "benchmark_answers_used": False,
            "historical_predictions_used": False,
            "human_review_status": "not_required_for_test_inference",
        }

        by_id[job_id] = record
        s31f.atomic_json(
            output_path,
            ordered_records(selected, by_id),
        )

        print(
            f"[{index:03d}/{len(selected):03d}] "
            f"{job_id} | "
            f"schema={'YES' if not errors else 'NO'}"
        )

        del (
            messages,
            image_inputs,
            video_inputs,
            video_kwargs,
            inputs,
            generated,
            trimmed,
        )
        gc.collect()
        torch.cuda.empty_cache()

    records = ordered_records(selected, by_id)
    s31f.write_review_csv(review_path, records)

    valid = sum(
        bool(record.get("schema_valid"))
        for record in records
    )

    print("=" * 108)
    print("Schema valid:", valid, "/", len(records))
    print("Output:", output_path)
    print("Benchmark questions used: NO")
    print("Benchmark options used: NO")
    print("Benchmark answers used: NO")
    print("Historical predictions used: NO")
    print(
        "FINAL_AUDIT:",
        "PASS" if valid == len(records) else "FAIL",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=Path,
        default=MODEL,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--run_name",
        default="full_1000",
    )
    parser.add_argument(
        "--max_videos",
        type=int,
        default=EXPECTED_JOBS,
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=6144,
    )
    parser.add_argument(
        "--preflight_only",
        action="store_true",
    )
    parser.add_argument(
        "--media_preflight_only",
        action="store_true",
    )

    args = parser.parse_args()

    if not 1 <= args.max_videos <= EXPECTED_JOBS:
        parser.error(
            f"--max_videos must be between 1 and {EXPECTED_JOBS}"
        )

    return args


if __name__ == "__main__":
    run(parse_args())
