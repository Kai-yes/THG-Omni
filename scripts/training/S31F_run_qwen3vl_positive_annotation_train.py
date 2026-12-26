#!/usr/bin/env python3
"""S31F: formal Qwen3-VL positive annotation for all training videos.

This script deliberately does not import or read S23C/S23E/S29 products.
S23B is used only as a package of videos, contact sheets and candidate nodes.
Core semantic labels must come from an explicit, frozen label catalogue.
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
import platform
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import transformers
from qwen_vl_utils import process_vision_info
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor


ROOT = _thg.ROOT
MODEL = _thg.VL
PACKAGE_ROOT = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
OUTPUT_ROOT = ROOT / "outputs/training/s31f_qwen3vl_positive_annotation_train_v1"
DEFAULT_CATALOG = ROOT / "outputs/training/s31b_qwen3vl_positive_annotation_pilot_v1/s31b_frozen_label_catalog.json"
DEFAULT_MER24_SAMPLES = ROOT / "outputs/sample_lists/MER24_samples.json"
CLAIM_TYPES = (
    "visible_attribute",
    "emotion_segment",
    "action_segment",
    "interaction",
    "intent_hypothesis",
)
ANNOTATION_SCHEMA_VERSION = "s31f_annotation_v1_positive_temporal"
VALIDATION_VERSION = "s31f_validation_v1_conservative_filters"
REQUESTED_VIDEO_FPS = 2.0

SYSTEM_PROMPT = """You are a conservative video scene-graph annotator.
Use only visible evidence from the video and labelled contact sheet. Audio is unavailable.
Candidate node IDs are incomplete hypotheses from an upstream tracker, not guaranteed identities.
Reuse a candidate ID only when its binding is visually clear. If an additional human is clearly
visible, declare one new neutral person_N ID in people and use it consistently. Never put an animal
or object in people. Never infer gender, name, relationship, occupation, emotion, action,
interaction or intent without observable evidence. Never create self-interactions. If identity
binding is ambiguous, mark identity_status as uncertain and omit claims that require that binding.
For closed-set fields, choose core_label from the supplied labels. For free-description fields,
set core_label to null and write only evidence-grounded free_description.
The free_description may add visible detail but must not change the core label. Normalized time is
video progress from 0.0 (start) to 1.0 (end), not seconds. Use short evidence-supported intervals.
Return exactly one JSON object and no markdown."""


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"Non-object at {path}:{number}")
            rows.append(value)
    return rows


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


def stable_key(*parts: object) -> str:
    joined = "|".join(str(item) for item in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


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


def node_id_from_item(item: Any) -> str | None:
    if isinstance(item, str):
        result = item.strip()
        return result or None
    if isinstance(item, dict):
        for key in ("visual_node_id", "node_id", "id"):
            result = str(item.get(key, "")).strip()
            if result:
                return result
    return None


def candidate_nodes(job: dict) -> list[str]:
    result = []
    for item in job.get("track_nodes", []):
        node_id = node_id_from_item(item)
        if node_id and node_id not in result:
            result.append(node_id)
    return result


def normalize_option_label(value: Any) -> str:
    text = str(value).strip()
    text = re.sub(r"^[A-Fa-f]\s*[\.)：:]\s*", "", text).strip()
    return text


def build_catalog(path: Path, mer24_samples: Path) -> None:
    """Build modes from dataset design; never use S23C or correct answers."""
    if not mer24_samples.is_file():
        raise FileNotFoundError(mer24_samples)
    rows = json.loads(mer24_samples.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("MER24 sample list must be a nonempty list")
    labels_by_sample_id = {}
    global_labels = []
    option_shapes = Counter()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise RuntimeError(f"MER24 row {index} is not an object")
        options = row.get("options")
        if not isinstance(options, list) or not options:
            raise RuntimeError(f"MER24 row {index} has no options")
        option_shapes[len(options)] += 1
        sample_id = str(row.get("sample_id", "")).strip()
        if not sample_id:
            raise RuntimeError(f"MER24 row {index} has no sample_id")
        if sample_id in labels_by_sample_id:
            raise RuntimeError(f"Duplicate MER24 sample_id: {sample_id}")
        sample_labels = []
        for option in options:
            label = normalize_option_label(option)
            if not label:
                raise RuntimeError(f"Empty MER24 option at row {index}")
            if label not in sample_labels:
                sample_labels.append(label)
            if label not in global_labels:
                global_labels.append(label)
        if len(sample_labels) != len(options):
            raise RuntimeError(f"Duplicate normalized options for MER24 sample {sample_id}")
        labels_by_sample_id[sample_id] = sample_labels
    free = {"mode": "free_description", "labels": []}
    catalogue = {
        "schema_version": "s31b_label_catalog_v2",
        "frozen": True,
        "construction": {
            "mer24_source": str(mer24_samples),
            "mer24_source_sha256": sha256(mer24_samples),
            "mer24_rows": len(rows),
            "mer24_option_length_distribution": dict(option_shapes),
            "benchmark_option_values_used": True,
            "benchmark_answer_final_answer_solution_values_accessed": False,
            "s23c_s23e_s29_values_used": False,
        },
        "datasets": {
            "social_iq": {claim_type: dict(free) for claim_type in CLAIM_TYPES},
            "mer24": {
                "visible_attribute": dict(free),
                "emotion_segment": {
                    "mode": "per_sample_closed_set",
                    "labels": [],
                    "labels_by_sample_id": labels_by_sample_id,
                },
                "action_segment": dict(free),
                "interaction": dict(free),
                "intent_hypothesis": dict(free),
            },
        },
    }
    atomic_json(path, catalogue)
    print("S31B FROZEN LABEL CATALOGUE BUILT")
    print("=" * 108)
    print("MER24 rows:", len(rows))
    print("MER24 per-sample option sets:", len(labels_by_sample_id))
    print("MER24 option counts per sample:", dict(Counter(len(x) for x in labels_by_sample_id.values())))
    print("MER24 global unique option values (not used as one pool):", len(global_labels))
    review_ids = sorted(labels_by_sample_id, key=lambda x: stable_key("S31B_CATALOG_REVIEW", x))[:10]
    print("Manual review sample sets:")
    for sample_id in review_ids:
        print(" ", sample_id, labels_by_sample_id[sample_id])
    print("Social-IQ semantic modes: free_description")
    print("S23C/S23E/S29 values used: NO")
    print("Benchmark correct answers used: NO")
    print("Output:", path)
    print("SHA256:", sha256(path))
    print("HUMAN_CONFIRM_LABELS_REQUIRED: YES")


def validate_catalog(path: Path) -> tuple[dict, str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen label catalogue not found: {path}. "
            "Do not run inference until dataset-native labels are frozen."
        )
    catalogue = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(catalogue, dict):
        raise RuntimeError("Label catalogue root must be an object")
    if catalogue.get("frozen") is not True:
        raise RuntimeError("Label catalogue must declare frozen=true")
    datasets = catalogue.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise RuntimeError("label catalogue requires nonempty datasets")
    for dataset, policies in datasets.items():
        if not isinstance(policies, dict):
            raise RuntimeError(f"Catalogue dataset {dataset} is not an object")
        for claim_type in CLAIM_TYPES:
            policy = policies.get(claim_type)
            if not isinstance(policy, dict):
                raise RuntimeError(f"Missing policy for {dataset}/{claim_type}")
            mode = policy.get("mode")
            values = policy.get("labels")
            if mode not in {"closed_set", "per_sample_closed_set", "free_description"}:
                raise RuntimeError(f"Invalid mode for {dataset}/{claim_type}")
            if not isinstance(values, list):
                raise RuntimeError(f"Invalid labels for {dataset}/{claim_type}")
            normalized = [str(value).strip() for value in values]
            if any(not value for value in normalized):
                raise RuntimeError(f"Empty label in {dataset}/{claim_type}")
            if len(normalized) != len(set(normalized)):
                raise RuntimeError(f"Duplicate labels in {dataset}/{claim_type}")
            if mode == "closed_set" and not normalized:
                raise RuntimeError(f"Empty closed set for {dataset}/{claim_type}")
            if mode == "per_sample_closed_set":
                by_sample = policy.get("labels_by_sample_id")
                if not isinstance(by_sample, dict) or not by_sample:
                    raise RuntimeError(f"Missing per-sample labels for {dataset}/{claim_type}")
                for sample_id, sample_labels in by_sample.items():
                    if not str(sample_id).strip() or not isinstance(sample_labels, list) or not sample_labels:
                        raise RuntimeError(f"Invalid per-sample labels for {dataset}/{claim_type}")
                    normalized_sample = [str(x).strip() for x in sample_labels]
                    if any(not x for x in normalized_sample) or len(normalized_sample) != len(set(normalized_sample)):
                        raise RuntimeError(f"Invalid per-sample option values for {sample_id}")
                    by_sample[sample_id] = normalized_sample
            if mode == "free_description" and normalized:
                raise RuntimeError(f"Free-description policy has labels for {dataset}/{claim_type}")
            policy["labels"] = normalized
    return catalogue, sha256(path)


def dataset_for_job(job: dict) -> str:
    found = set()
    for value in job.get("source_sample_ids", []):
        text = str(value).lower()
        if re.match(r"^social[_-]?iq", text):
            found.add("social_iq")
        elif text.startswith("mer24"):
            found.add("mer24")
    if len(found) != 1:
        raise RuntimeError(
            f"Cannot identify one dataset for {job.get('annotation_job_id')}: {sorted(found)}"
        )
    return next(iter(found))


def policies_for_job(catalogue: dict, job: dict) -> dict[str, dict]:
    dataset = dataset_for_job(job)
    policies = catalogue["datasets"].get(dataset)
    if not isinstance(policies, dict):
        raise RuntimeError(f"No frozen policies for dataset={dataset!r}")
    resolved = json.loads(json.dumps(policies, ensure_ascii=False))
    for claim_type, policy in resolved.items():
        if policy["mode"] != "per_sample_closed_set":
            continue
        by_sample = policy.pop("labels_by_sample_id")
        selected_labels = []
        matched_ids = []
        for raw_id in job.get("source_sample_ids", []):
            sample_id = str(raw_id)
            if sample_id not in by_sample:
                continue
            matched_ids.append(sample_id)
            for label in by_sample[sample_id]:
                if label not in selected_labels:
                    selected_labels.append(label)
        if not matched_ids or not selected_labels:
            raise RuntimeError(
                f"No sample-specific labels matched for {job.get('annotation_job_id')}/{claim_type}"
            )
        policy["mode"] = "closed_set"
        policy["labels"] = selected_labels
        policy["source_sample_ids"] = matched_ids
    return resolved


def safe_job(job: dict) -> tuple[bool, list[str]]:
    errors = []
    if str(job.get("package_status", "")).lower() != "ok":
        errors.append("package_status_not_ok")
    if not Path(str(job.get("video_path", ""))).is_file():
        errors.append("video_missing")
    sheet = str(job.get("contact_sheet_path", "")).strip()
    if not sheet or not Path(sheet).is_file():
        errors.append("contact_sheet_missing")
    if not candidate_nodes(job):
        errors.append("no_candidate_nodes")
    if not str(job.get("annotation_job_id", "")).strip():
        errors.append("missing_annotation_job_id")
    return not errors, errors


def select_jobs(rows: list[dict], catalogue: dict, count: int) -> list[dict]:
    grouped: dict[str, list[dict]] = {"social_iq": [], "mer24": []}
    for job in rows:
        ok, _ = safe_job(job)
        if not ok:
            continue
        policies_for_job(catalogue, job)
        grouped[dataset_for_job(job)].append(job)
    for dataset, jobs in grouped.items():
        jobs.sort(key=lambda row: stable_key("S31F", dataset, row["annotation_job_id"]))
    selected = []
    offsets = Counter()
    order = ("social_iq", "mer24")
    while len(selected) < count:
        progressed = False
        for dataset in order:
            index = offsets[dataset]
            if index < len(grouped[dataset]) and len(selected) < count:
                selected.append(grouped[dataset][index])
                offsets[dataset] += 1
                progressed = True
        if not progressed:
            break
    if len(selected) != count:
        raise RuntimeError(f"Requested {count} jobs, only {len(selected)} eligible")
    return selected


def output_schema() -> dict:
    return {
        "video_summary": "short visible-only description",
        "shot_boundaries": [{
            "ratio": 0.4,
            "description": "brief visible description of the shot change",
        }],
        "people": [{
            "node_id": "one candidate ID or one newly declared neutral person_N ID",
            "visual_description": "appearance without inferred identity",
            "identity_status": "clear or uncertain",
            "evidence_ratios": [0.0],
        }],
        "visible_attributes": [{
            "node_id": "ID declared in people", "core_label": "allowed label or null",
            "free_description": "visible detail", "start_ratio": 0.0,
            "end_ratio": 0.2, "evidence_ratios": [0.0],
            "confidence": "high, medium or low",
        }],
        "emotion_segments": [{
            "node_id": "ID declared in people", "core_label": "allowed label or null",
            "free_description": "observable affect cues", "start_ratio": 0.0,
            "end_ratio": 0.2, "evidence_ratios": [0.0],
            "confidence": "high, medium or low",
        }],
        "action_segments": [{
            "node_id": "ID declared in people", "core_label": "allowed label or null",
            "free_description": "observable action", "start_ratio": 0.0,
            "end_ratio": 0.2, "evidence_ratios": [0.0],
            "confidence": "high, medium or low",
        }],
        "interactions": [{
            "subject_node_id": "ID declared in people",
            "object_node_id": "different ID declared in people",
            "core_label": "allowed label or null", "free_description": "visible interaction",
            "start_ratio": 0.0, "end_ratio": 0.2,
            "evidence_ratios": [0.0], "confidence": "high, medium or low",
        }],
        "intent_hypotheses": [{
            "node_id": "ID declared in people", "core_label": "allowed label or null",
            "free_description": "conservative hypothesis and cues",
            "start_ratio": 0.0, "end_ratio": 0.2,
            "evidence_ratios": [0.0], "confidence": "medium or low",
        }],
        "annotation_limits": ["uncertainties or omitted aspects"],
    }


def build_messages(job: dict, policies: dict[str, dict]) -> list[dict]:
    nodes = candidate_nodes(job)
    request = {
        "annotation_job_id": job["annotation_job_id"],
        "dataset": dataset_for_job(job),
        "candidate_node_ids": nodes,
        "semantic_policies": policies,
        "required_output_schema": output_schema(),
        "rules": [
            "Annotate positive, visibly supported facts only.",
            "Empty lists are valid when evidence is insufficient.",
            "Do not force one item for every claim type or every node.",
            "Candidate node IDs are hints and may omit a visible human.",
            "Every used node ID must be declared exactly once in people.",
            "For a clearly visible additional human, declare a neutral person_N ID.",
            "Never declare an animal or object in people.",
            "Do not copy labels into free_description without visual evidence.",
            "Do not use audio or claim to have heard speech.",
            "For closed_set, core_label must be one listed label.",
            "For free_description, core_label must be null and free_description carries the claim.",
            "Use at most three items in each semantic claim list.",
            "Never repeat overlapping or near-duplicate semantic items.",
            "If evidence is insufficient, return an empty list instead of an incomplete item.",
            "Return exactly one complete JSON object and stop immediately after its closing brace.",
            "Keep each free_description within 25 English words.",
            "Use one to three decisive evidence_ratios per item, never a dense timeline.",
            "Evidence ratios are normalized video progress values from 0.0 to 1.0.",
            "Detect visible shot boundaries before assigning appearance attributes.",
            "Every visible attribute requires start_ratio and end_ratio.",
            "Never carry clothing color or another appearance attribute across a shot boundary unless it remains visibly supported.",
        ],
    }
    content = [
        {
            "type": "video",
            "video": str(job["video_path"]),
            "fps": REQUESTED_VIDEO_FPS,
        },
        {"type": "image", "image": str(job["contact_sheet_path"])},
        {"type": "text", "text": json.dumps(request, ensure_ascii=False)},
    ]
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]


def finite_ratio(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


def normalize_annotation(
    value: Any,
    policies: dict[str, dict],
) -> tuple[Any, list[str], list[str]]:
    """Apply semantics-preserving repairs and record every action."""
    if not isinstance(value, dict):
        return value, [], []
    actions = []
    filter_actions = []

    # A null annotation_limits value carries no semantic content and is
    # deterministically equivalent to an empty list of limitations.
    if value.get("annotation_limits") is None:
        value["annotation_limits"] = []
        actions.append("annotation_limits_null_to_empty_list")

    field_map = {
        "visible_attributes": "visible_attribute",
        "emotion_segments": "emotion_segment",
        "action_segments": "action_segment",
        "interactions": "interaction",
        "intent_hypotheses": "intent_hypothesis",
    }
    for field, claim_type in field_map.items():
        policy = policies[claim_type]
        items = value.get(field)
        if not isinstance(items, list):
            continue

        # A closed-set claim without a selected catalogue label is not a
        # valid positive annotation. Remove it instead of guessing a label
        # from benchmark candidates. Non-null out-of-catalogue labels remain
        # invalid and must be regenerated.
        if policy["mode"] == "closed_set":
            kept_items = []
            for index, item in enumerate(items):
                if (
                    isinstance(item, dict)
                    and item.get("core_label") is None
                ):
                    filter_actions.append(
                        f"{field}_{index}_removed_null_closed_set_label"
                    )
                    continue
                kept_items.append(item)
            value[field] = kept_items
            continue

        if policy["mode"] != "free_description":
            continue

        for index, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            if item.get("core_label") is not None:
                item["core_label"] = None
                actions.append(f"{field}_{index}_core_label_to_null")
            evidence = item.get("evidence_ratios")
            if isinstance(evidence, list) and len(evidence) > 3:
                chosen = [evidence[0], evidence[len(evidence) // 2], evidence[-1]]
                item["evidence_ratios"] = list(dict.fromkeys(chosen))
                actions.append(f"{field}_{index}_evidence_ratios_thinned_to_three")

    people = value.get("people")
    if isinstance(people, list):
        kept_people = []
        for index, item in enumerate(people):
            if not isinstance(item, dict):
                kept_people.append(item)
                continue
            node_id = str(item.get("node_id", "")).strip()
            if human_node_id(node_id):
                kept_people.append(item)
            else:
                filter_actions.append(f"people_{index}_nonhuman_node_removed:{node_id}")
        value["people"] = kept_people

    declared = {
        str(item.get("node_id", "")).strip()
        for item in value.get("people", [])
        if isinstance(item, dict) and str(item.get("node_id", "")).strip()
    }
    for field in field_map:
        items = value.get(field)
        if not isinstance(items, list):
            continue
        kept = []
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                kept.append(item)
                continue
            if field == "interactions":
                subject = str(item.get("subject_node_id", "")).strip()
                obj = str(item.get("object_node_id", "")).strip()
                node_valid = subject in declared and obj in declared and subject != obj
            else:
                node_id = str(item.get("node_id", "")).strip()
                node_valid = node_id in declared
            start, end = item.get("start_ratio"), item.get("end_ratio")
            time_valid = finite_ratio(start) and finite_ratio(end) and start < end
            if not node_valid:
                filter_actions.append(f"{field}_{index}_unbound_node_item_removed")
                continue
            if not time_valid:
                filter_actions.append(f"{field}_{index}_invalid_time_item_removed")
                continue
            kept.append(item)
        value[field] = kept
    return value, actions, filter_actions


def human_node_id(value: Any) -> bool:
    text = str(value or "").strip().lower()
    return bool(re.fullmatch(r"(?:visual_)?(?:person|man|woman|boy|girl|child)_\d+", text))


def validate_annotation(value: Any, policies: dict[str, dict]) -> list[str]:
    if not isinstance(value, dict):
        return ["root_not_object"]
    errors = []
    list_map = {
        "visible_attributes": "visible_attribute",
        "emotion_segments": "emotion_segment",
        "action_segments": "action_segment",
        "interactions": "interaction",
        "intent_hypotheses": "intent_hypothesis",
    }
    if not isinstance(value.get("video_summary"), str):
        errors.append("video_summary_not_string")
    boundaries = value.get("shot_boundaries")
    if not isinstance(boundaries, list):
        errors.append("shot_boundaries_not_list")
    else:
        for index, boundary in enumerate(boundaries):
            if not isinstance(boundary, dict) or not finite_ratio(boundary.get("ratio")):
                errors.append(f"shot_boundary_{index}_invalid")
    people = value.get("people")
    declared_ids = []
    if not isinstance(people, list):
        errors.append("people_not_list")
    else:
        for index, item in enumerate(people):
            if not isinstance(item, dict):
                errors.append(f"people_{index}_not_object")
                continue
            node_id = str(item.get("node_id", "")).strip()
            if not human_node_id(node_id):
                errors.append(f"people_{index}_invalid_human_node_id")
            if node_id:
                declared_ids.append(node_id)
        if len(declared_ids) != len(set(declared_ids)):
            errors.append("people_duplicate_node_id")
    declared = set(declared_ids)
    for field, claim_type in list_map.items():
        items = value.get(field)
        if not isinstance(items, list):
            errors.append(f"{field}_not_list")
            continue
        for index, item in enumerate(items):
            prefix = f"{field}_{index}"
            if not isinstance(item, dict):
                errors.append(prefix + "_not_object")
                continue
            policy = policies[claim_type]
            if policy["mode"] == "closed_set":
                if item.get("core_label") not in policy["labels"]:
                    errors.append(prefix + "_label_outside_catalogue")
            else:
                if item.get("core_label") is not None:
                    errors.append(prefix + "_free_mode_core_label_not_null")
                if not str(item.get("free_description", "")).strip():
                    errors.append(prefix + "_empty_free_description")
            if field == "interactions":
                subject = item.get("subject_node_id")
                obj = item.get("object_node_id")
                if subject not in declared or obj not in declared:
                    errors.append(prefix + "_invalid_node")
                if subject == obj:
                    errors.append(prefix + "_self_interaction")
            elif item.get("node_id") not in declared:
                errors.append(prefix + "_invalid_node")
            start, end = item.get("start_ratio"), item.get("end_ratio")
            if not finite_ratio(start) or not finite_ratio(end) or start >= end:
                errors.append(prefix + "_invalid_time")
            if item.get("confidence") not in {"high", "medium", "low"}:
                errors.append(prefix + "_invalid_confidence")
            evidence = item.get("evidence_ratios")
            if not isinstance(evidence, list) or not evidence:
                errors.append(prefix + "_evidence_ratios_invalid")
            elif any(not finite_ratio(point) for point in evidence):
                errors.append(prefix + "_evidence_ratio_out_of_range")
            elif len(evidence) > 3:
                errors.append(prefix + "_too_many_evidence_ratios")
    if not isinstance(value.get("annotation_limits"), list):
        errors.append("annotation_limits_not_list")
    return sorted(set(errors))


def environment_record() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def prepare_processor_inputs(processor, job: dict, policies: dict[str, dict]):
    """Prepare one-video Qwen3-VL inputs without loading model weights."""
    messages = build_messages(job, policies)
    image_inputs, video_pairs, video_kwargs = process_vision_info(
        messages,
        return_video_kwargs=True,
        return_video_metadata=True,
        image_patch_size=16,
    )
    if not isinstance(video_pairs, list) or len(video_pairs) != 1:
        raise RuntimeError(
            f"S31F requires exactly one decoded video, got "
            f"{None if video_pairs is None else len(video_pairs)}"
        )
    video_inputs, video_metadata = [], []
    for index, pair in enumerate(video_pairs):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise RuntimeError(
                f"Video item {index} is not a (frames, metadata) tuple"
            )
        frames, metadata = pair
        video_inputs.append(frames)
        video_metadata.append(metadata)
    video_kwargs["video_metadata"] = video_metadata
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt", **video_kwargs,
    )
    return messages, image_inputs, video_inputs, video_kwargs, inputs


def write_review_csv(path: Path, records: list[dict]) -> None:
    fields = [
        "annotation_job_id", "video_key", "source_group", "schema_valid",
        "identity_checked", "time_checked", "labels_checked",
        "visual_support_checked", "human_accept", "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({
                "annotation_job_id": record["annotation_job_id"],
                "video_key": record.get("video_key", ""),
                "source_group": record.get("source_group", ""),
                "schema_valid": "YES" if record.get("schema_valid") else "NO",
                "identity_checked": "",
                "time_checked": "",
                "labels_checked": "",
                "visual_support_checked": "",
                "human_accept": "",
                "notes": "",
            })


def run(args: argparse.Namespace) -> None:
    if args.split != "train":
        raise RuntimeError("S31F formal annotation permits the train split only")
    catalogue, catalogue_hash = validate_catalog(args.label_catalog)
    manifest = args.package_root / "s23b_train_annotation_manifest.jsonl"
    rows = load_jsonl(manifest)
    if len(rows) != 604:
        raise RuntimeError(
            f"Frozen S23B train manifest must contain 604 rows, found {len(rows)}"
        )
    selected = select_jobs(rows, catalogue, args.max_videos)
    output_dir = args.output_root / f"formal_train_{args.max_videos}"
    output_path = output_dir / "s31f_qwen3vl_train_annotations.json"
    review_path = output_dir / "s31f_train_human_review.csv"
    protocol_path = output_dir / "s31f_protocol.json"
    protocol = {
        "stage": "S31F", "split": args.split, "model": str(args.model_path),
        "model_file_audit_only": bool(args.preflight_only),
        "selected_jobs": [job["annotation_job_id"] for job in selected],
        "selection_rule": "dataset-stratified sha256(S31F|dataset|annotation_job_id)",
        "source_manifest": str(manifest),
        "source_manifest_sha256": sha256(manifest),
        "label_catalog": str(args.label_catalog), "label_catalog_sha256": catalogue_hash,
        "benchmark_option_values_used_for_catalogue": True,
        "benchmark_correct_answers_used": False,
        "s23c_imported": False, "s23c_outputs_read": False,
        "s23e_outputs_read": False, "s29_outputs_read": False,
        "audio_used": False, "final_test_loaded": False,
        "human_review_required_after_run": True,
        "formal_train_annotation": True,
        "expected_frozen_train_manifest_rows": 604,
        "annotation_schema_version": ANNOTATION_SCHEMA_VERSION,
        "validation_version": VALIDATION_VERSION,
        "candidate_nodes_are_closed_world": False,
        "semantic_repair_policy": ["free_mode_core_label_to_null"],
        "conservative_filter_policy": [
            "remove_nonhuman_entries_from_people",
            "remove_semantic_items_with_unbound_person_nodes",
            "remove_semantic_items_with_invalid_normalized_time",
        ],
        "media_routing": "decoded_frames_and_metadata_passed_separately",
        "requested_video_fps": REQUESTED_VIDEO_FPS,
        "environment": environment_record(),
    }
    atomic_json(protocol_path, protocol)
    print("S31F QWEN3-VL FORMAL TRAIN ANNOTATION")
    print("=" * 108)
    print("Selected:", len(selected))
    print("Source groups:", dict(Counter(str(x.get("source_group")) for x in selected)))
    print("Datasets:", dict(Counter(dataset_for_job(x) for x in selected)))
    print("S23C imported/read: NO / NO")
    print("Final test loaded: NO")
    print("Audio used: NO")
    if args.preflight_only:
        print("Model loaded: NO")
        print("Protocol:", protocol_path)
        print("FINAL_AUDIT: PASS")
        return
    existing = []
    if output_path.is_file():
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        existing = loaded if isinstance(loaded, list) else []
    by_id = {str(row.get("annotation_job_id")): row for row in existing}
    # Revalidate complete saved JSON before deciding which jobs require GPU inference.
    # This preserves earlier valid generations and recovers semantics-preserving cases.
    revalidated = 0
    for job in selected:
        job_id = str(job["annotation_job_id"])
        saved = by_id.get(job_id)
        if not isinstance(saved, dict):
            continue
        policies = policies_for_job(catalogue, job)
        annotation, repairs, filters = normalize_annotation(
            saved.get("annotation"), policies
        )
        errors = validate_annotation(annotation, policies)
        saved["annotation"] = annotation
        saved["schema_valid"] = not errors
        saved["validation_errors"] = errors
        saved["validation_version"] = VALIDATION_VERSION
        prior_repairs = saved.get("format_repair_actions")
        if not isinstance(prior_repairs, list):
            prior_repairs = []
        saved["format_repair_actions"] = list(dict.fromkeys(prior_repairs + repairs))
        prior_filters = saved.get("conservative_filter_actions")
        if not isinstance(prior_filters, list):
            prior_filters = []
        saved["conservative_filter_actions"] = list(
            dict.fromkeys(prior_filters + filters)
        )
        revalidated += 1
    if revalidated:
        atomic_json(
            output_path,
            [
                by_id[str(job["annotation_job_id"])]
                for job in selected
                if str(job["annotation_job_id"]) in by_id
            ],
        )
        print("Existing records revalidated:", revalidated)
    pending = []
    for job in selected:
        job_id = str(job["annotation_job_id"])
        saved = by_id.get(job_id)
        if not (
            saved
            and saved.get("schema_valid")
            and saved.get("schema_version") == ANNOTATION_SCHEMA_VERSION
        ):
            pending.append(job)
    if not pending and not args.media_preflight_only:
        records = [by_id[str(job["annotation_job_id"])] for job in selected]
        write_review_csv(review_path, records)
        print("All selected records already match:", ANNOTATION_SCHEMA_VERSION)
        print("Model loaded: NO")
        print("Schema valid:", len(records), "/", len(records))
        print("Output:", output_path)
        print("FINAL_AUDIT: PASS")
        return
    processor = Qwen3VLProcessor.from_pretrained(str(args.model_path), local_files_only=True)
    if args.media_preflight_only:
        job = selected[0]
        policies = policies_for_job(catalogue, job)
        prepared = prepare_processor_inputs(processor, job, policies)
        messages, image_inputs, video_inputs, video_kwargs, inputs = prepared
        print("Media processor: PASS")
        print("Media preflight job:", job["annotation_job_id"])
        print("Decoded videos:", len(video_inputs))
        print("Decoded video shape:", tuple(video_inputs[0].shape))
        print(
            "Metadata fps:",
            video_kwargs["video_metadata"][0].get("fps"),
        )
        print(
            "Metadata keys:",
            sorted(video_kwargs["video_metadata"][0]),
        )
        print("Processor input keys:", sorted(inputs.keys()))
        print("Model loaded: NO")
        print("FINAL_AUDIT: PASS")
        return
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model_path), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="auto",
    ).eval()
    for index, job in enumerate(selected, 1):
        job_id = str(job["annotation_job_id"])
        if (
            job_id in by_id
            and by_id[job_id].get("schema_valid")
            and by_id[job_id].get("schema_version") == ANNOTATION_SCHEMA_VERSION
        ):
            print(f"[{index:03d}/{len(selected):03d}] {job_id} | RESUME")
            continue
        policies = policies_for_job(catalogue, job)
        messages, image_inputs, video_inputs, video_kwargs, inputs = (
            prepare_processor_inputs(processor, job, policies)
        )
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False, use_cache=True,
            )
        trimmed = generated[:, inputs.input_ids.shape[1]:]
        raw = processor.batch_decode(
            trimmed, skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        annotation = extract_json_object(raw)
        annotation, repairs, filters = normalize_annotation(annotation, policies)
        errors = validate_annotation(annotation, policies)
        metadata = video_kwargs["video_metadata"][0]
        frame_indices = metadata.get("frames_indices", [])
        if hasattr(frame_indices, "tolist"):
            frame_indices = frame_indices.tolist()
        frame_indices = [int(value) for value in frame_indices]
        record = {
            "annotation_job_id": job_id,
            "video_key": job.get("video_key"),
            "source_group": job.get("source_group"), "dataset": dataset_for_job(job),
            "candidate_nodes": candidate_nodes(job),
            "allowed_labels_sha256": hashlib.sha256(
                json.dumps(policies, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "schema_version": ANNOTATION_SCHEMA_VERSION,
            "media_provenance": {
                "routing": "decoded_frames_and_metadata_passed_separately",
                "requested_fps": REQUESTED_VIDEO_FPS,
                "source_fps": float(metadata["fps"]),
                "source_total_num_frames": int(metadata["total_num_frames"]),
                "sampled_frame_count": int(video_inputs[0].shape[0]),
                "first_sampled_frame_index": frame_indices[0] if frame_indices else None,
                "last_sampled_frame_index": frame_indices[-1] if frame_indices else None,
            },
            "annotation": annotation, "raw_output": raw,
            "schema_valid": not errors, "validation_errors": errors,
            "validation_version": VALIDATION_VERSION,
            "format_repair_actions": repairs,
            "conservative_filter_actions": filters,
            "audio_used": False, "human_review_status": "pending",
        }
        by_id[job_id] = record
        ordered = [by_id[str(item["annotation_job_id"])] for item in selected if str(item["annotation_job_id"]) in by_id]
        atomic_json(output_path, ordered)
        print(f"[{index:03d}/{len(selected):03d}] {job_id} | schema={'YES' if not errors else 'NO'}")
        del messages, image_inputs, video_inputs, video_kwargs, inputs, generated, trimmed
        gc.collect()
        torch.cuda.empty_cache()
    records = [by_id[str(job["annotation_job_id"])] for job in selected]
    write_review_csv(review_path, records)
    valid = sum(bool(row.get("schema_valid")) for row in records)
    print("=" * 108)
    print("Schema valid:", valid, "/", len(records))
    print("Output:", output_path)
    print("Human review:", review_path)
    print("Human review completed: NO")
    print("FINAL_AUDIT:", "PASS" if valid == len(records) else "FAIL")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=("train",))
    parser.add_argument("--model_path", type=Path, default=MODEL)
    parser.add_argument("--package_root", type=Path, default=PACKAGE_ROOT)
    parser.add_argument("--output_root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--label_catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--max_videos", type=int, default=604)
    parser.add_argument("--max_new_tokens", type=int, default=6144)
    parser.add_argument("--preflight_only", action="store_true")
    parser.add_argument("--media_preflight_only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_videos <= 604:
        parser.error("--max_videos must be between 1 and 604")
    return args


if __name__ == "__main__":
    run(parse_args())
