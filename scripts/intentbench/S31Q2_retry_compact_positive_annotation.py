#!/usr/bin/env python3
"""Compact retry for incomplete S31Q JSON generations."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import json
import sys
from pathlib import Path


ROOT = _thg.ROOT
INTENTBENCH_SCRIPTS = ROOT / "scripts/intentbench"

if str(INTENTBENCH_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(INTENTBENCH_SCRIPTS))

import S31Q_run_qwen3vl_positive_annotation as q


COMPACT_SYSTEM_PROMPT = """You are a conservative video scene-graph annotator.
Use only visible evidence from the video and labelled contact sheet. Audio, benchmark questions,
answer candidates, correct answers, and historical predictions are unavailable.
Candidate node IDs are tracker hints rather than guaranteed identities. Use an ID only when its
visual binding is clear. Never place an animal or object in people. Do not infer names,
relationships, occupations, emotions, actions, interactions, or intentions without visible cues.
All semantic fields use free descriptions, so core_label must always be null.
Produce a deliberately compact annotation. Return exactly one complete JSON object, with no
markdown, commentary, repeated fields, or text after the closing brace."""


def compact_build_messages(job: dict) -> list[dict]:
    policies = q.free_policies()

    request = {
        "annotation_job_id": str(job["annotation_job_id"]),
        "dataset": q.dataset_for_job(job),
        "candidate_node_ids": q.s31f.candidate_nodes(job),
        "semantic_policies": policies,
        "required_output_schema": q.s31f.output_schema(),
        "compact_output_limits": {
            "video_summary": "at most 12 English words",
            "shot_boundaries": "return an empty list",
            "people": "at most 4 clearly visible humans",
            "people_visual_description": "at most 10 English words",
            "visible_attributes": "at most 1 item total",
            "emotion_segments": "at most 1 item total",
            "action_segments": "at most 1 item total",
            "interactions": "at most 1 item total",
            "intent_hypotheses": "at most 1 item total",
            "free_description": "at most 12 English words",
            "evidence_ratios": "exactly 1 decisive ratio",
            "annotation_limits": "at most 2 short strings",
        },
        "rules": [
            "Return positive visibly supported facts only.",
            "Return exactly the required top-level fields once.",
            "Never repeat a person, claim, field, or JSON fragment.",
            "Empty semantic lists are valid and preferred when evidence is weak.",
            "Declare each used node exactly once in people.",
            "A new visible human may use a neutral person_N ID.",
            "Every semantic claim must bind to a declared person.",
            "Never create a self-interaction.",
            "core_label must be null in every semantic claim.",
            "Every semantic claim requires start_ratio and end_ratio.",
            "Use normalized video positions from 0.0 to 1.0.",
            "Use exactly one evidence ratio per semantic claim.",
            "Use high, medium, or low confidence.",
            "Do not use audio or claim to have heard speech.",
            "Do not include a benchmark question, option, answer, or prediction.",
            "Stop immediately after the final closing brace.",
        ],
    }

    content = [
        {
            "type": "video",
            "video": str(job["video_path"]),
            "fps": q.REQUESTED_VIDEO_FPS,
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
            "content": [
                {
                    "type": "text",
                    "text": COMPACT_SYSTEM_PROMPT,
                }
            ],
        },
        {
            "role": "user",
            "content": content,
        },
    ]


def write_retry_protocol(args) -> None:
    output_dir = args.output_root / args.run_name
    output_path = output_dir / "s31q_qwen3vl_annotations.json"

    invalid_ids = []
    input_hash = None

    if output_path.is_file():
        rows = json.loads(output_path.read_text(encoding="utf-8"))
        invalid_ids = [
            str(row.get("annotation_job_id"))
            for row in rows
            if not row.get("schema_valid")
        ]
        input_hash = q.s31f.sha256(output_path)

    protocol = {
        "stage": "S31Q2",
        "purpose": "compact_retry_for_incomplete_json_only",
        "input_output_path": str(output_path),
        "input_sha256": input_hash,
        "invalid_annotation_job_ids": invalid_ids,
        "expected_retry_count": len(invalid_ids),
        "semantic_source_changed": False,
        "output_schema_changed": False,
        "annotation_density_reduced": True,
        "compact_limits": {
            "maximum_people": 4,
            "maximum_items_per_semantic_field": 1,
            "evidence_ratios_per_claim": 1,
            "shot_boundaries": 0,
        },
        "benchmark_questions_used": False,
        "benchmark_options_used": False,
        "benchmark_answers_used": False,
        "historical_predictions_used": False,
        "audio_used": False,
    }

    q.s31f.atomic_json(
        output_dir / "s31q2_compact_retry_protocol.json",
        protocol,
    )


if __name__ == "__main__":
    q.build_messages = compact_build_messages
    parsed_args = q.parse_args()
    write_retry_protocol(parsed_args)
    q.run(parsed_args)
