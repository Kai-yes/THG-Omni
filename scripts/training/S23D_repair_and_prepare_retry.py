#!/usr/bin/env python3
"""Deterministically repair S23C formats and prepare retry-only manifests.

Only unambiguous representation changes are allowed. Semantic labels, node
identity, evidence text and temporal boundaries are never guessed.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


ROOT = _thg.ROOT
S23B = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
S23C = ROOT / "outputs/training/s23c_semantic_video_annotations_v1"
OUTPUT = ROOT / "outputs/training/s23d_format_repair_v1"
RETRY_PACKAGES = OUTPUT / "retry_packages"
SPLITS = ("development", "train", "final_test")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_ratio(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0.0 <= float(value) <= 1.0
    )


def parse_unambiguous_ratio(value):
    """Return (converted value, action) or (original value, None)."""
    if valid_ratio(value):
        return float(value), None
    if not isinstance(value, str):
        return value, None
    text = value.strip().lower()
    if text in {"start", "beginning", "video start", "at start"}:
        return 0.0, "temporal_word_start_to_zero"
    if text in {"end", "ending", "video end", "at end"}:
        return 1.0, "temporal_word_end_to_one"
    percent = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*%\s*", text)
    if percent:
        number = float(percent.group(1))
        if 0.0 <= number <= 100.0:
            return number / 100.0, "percentage_string_to_ratio"
        return value, None
    # Accept a single plain numeric token only. Ranges and timestamps are not guessed.
    numeric = re.fullmatch(r"\s*(?:ratio\s*[:=]\s*)?([01](?:\.\d+)?)\s*", text)
    if numeric:
        number = float(numeric.group(1))
        if 0.0 <= number <= 1.0:
            return number, "numeric_string_to_ratio"
    return value, None


def repair_times(annotation):
    repaired = copy.deepcopy(annotation)
    actions = []
    if not isinstance(repaired, dict):
        return repaired, actions

    people = repaired.get("people")
    if isinstance(people, list):
        for person in people:
            if not isinstance(person, dict):
                continue
            for field in ("emotion_segments", "action_segments"):
                segments = person.get(field)
                if not isinstance(segments, list):
                    continue
                for segment in segments:
                    if isinstance(segment, dict):
                        repair_time_pair(segment, actions)

    for field in ("interactions", "intent_hypotheses"):
        items = repaired.get(field)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                repair_time_pair(item, actions)
    return repaired, actions


def repair_time_pair(item, actions):
    for field in ("start_ratio", "end_ratio"):
        if field not in item:
            continue
        converted, action = parse_unambiguous_ratio(item[field])
        if action:
            item[field] = converted
            actions.append(action)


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
            node_field = "subject" if field == "interactions" else "person"
            if str(item.get(node_field, "")) not in allowed_nodes:
                errors.append(f"{field}_{index}_unknown_{node_field}")
    return sorted(set(errors))


def main(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    retry_root = args.output_dir / "retry_packages"
    retry_root.mkdir(parents=True, exist_ok=True)
    global_summary = {}

    for split in SPLITS:
        result_path = args.s23c_root / f"{split}.json"
        manifest_path = args.s23b_root / f"s23b_{split}_annotation_manifest.jsonl"
        results = load_json(result_path)
        manifest = load_jsonl(manifest_path)
        jobs = {x["annotation_job_id"]: x for x in manifest}
        if len(jobs) != len(manifest):
            raise RuntimeError(f"Duplicate S23B job IDs in {split}")
        repaired_rows = []
        retry_jobs = []
        actions = Counter()
        error_counts = Counter()

        for row in results:
            updated = copy.deepcopy(row)
            annotation = updated.get("annotation")
            if annotation is not None:
                annotation, row_actions = repair_times(annotation)
                updated["annotation"] = annotation
            else:
                row_actions = []
            actions.update(row_actions)
            allowed_nodes = set(updated.get("track_nodes", []))
            errors = validate_annotation(annotation, allowed_nodes) if annotation is not None else ["unparsed_json"]
            updated["s23d_repair_actions"] = row_actions
            updated["s23d_schema_valid"] = not errors
            updated["s23d_validation_errors"] = errors
            repaired_rows.append(updated)
            error_counts.update(errors)
            if errors:
                job_id = updated["annotation_job_id"]
                if job_id not in jobs:
                    raise RuntimeError(f"Missing S23B package for retry: {job_id}")
                retry_jobs.append(jobs[job_id])

        repaired_path = args.output_dir / f"{split}_format_repaired.json"
        atomic_json(repaired_path, repaired_rows)
        write_jsonl(retry_root / f"s23b_{split}_annotation_manifest.jsonl", retry_jobs)
        valid_before = sum(bool(x.get("schema_valid")) for x in results)
        valid_after = sum(bool(x.get("s23d_schema_valid")) for x in repaired_rows)
        global_summary[split] = {
            "rows": len(results),
            "valid_before": valid_before,
            "valid_after": valid_after,
            "recovered_by_deterministic_repair": valid_after - valid_before,
            "retry_required": len(retry_jobs),
            "repair_actions": dict(actions),
            "remaining_error_counts": dict(error_counts),
            "source_sha256": file_sha256(result_path),
            "repaired_sha256": file_sha256(repaired_path),
            "retry_manifest_sha256": file_sha256(retry_root / f"s23b_{split}_annotation_manifest.jsonl"),
        }

    train_jobs = {
        row["video_key"] for row in load_jsonl(retry_root / "s23b_train_annotation_manifest.jsonl")
    }
    dev_jobs = {
        row["video_key"] for row in load_jsonl(retry_root / "s23b_development_annotation_manifest.jsonl")
    }
    test_jobs = {
        row["video_key"] for row in load_jsonl(retry_root / "s23b_final_test_annotation_manifest.jsonl")
    }
    checks = {
        "train_development_retry_disjoint": not (train_jobs & dev_jobs),
        "training_test_retry_disjoint": not ((train_jobs | dev_jobs) & test_jobs),
        "all_rows_accounted_for": all(
            global_summary[s]["valid_after"] + global_summary[s]["retry_required"] == global_summary[s]["rows"]
            for s in SPLITS
        ),
    }
    summary = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "splits": global_summary,
        "checks": checks,
        "scientific_integrity": {
            "semantic_labels_modified": False,
            "node_ids_modified": False,
            "ambiguous_times_guessed": False,
            "benchmark_ground_truth_used": False,
            "benchmark_questions_used": False,
            "prediction_used": False,
        },
    }
    atomic_json(args.output_dir / "s23d_repair_summary.json", summary)

    print("=" * 110)
    print("S23D — DETERMINISTIC FORMAT REPAIR")
    print("=" * 110)
    for split in SPLITS:
        item = global_summary[split]
        print("-" * 110)
        print("split:", split)
        print("rows:", item["rows"])
        print("valid_before:", item["valid_before"])
        print("valid_after:", item["valid_after"])
        print("recovered:", item["recovered_by_deterministic_repair"])
        print("retry_required:", item["retry_required"])
        print("repair_actions:", item["repair_actions"])
        print("remaining_error_counts:", item["remaining_error_counts"])
    print("-" * 110)
    print("Training/test retry overlap:", len((train_jobs | dev_jobs) & test_jobs))
    print("Semantic labels modified: NO")
    print("Benchmark GT / questions / predictions used: NO")
    print("Retry package root:", retry_root.resolve())
    print("FINAL_AUDIT:", summary["status"])
    if summary["status"] != "PASS":
        raise SystemExit(1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s23b_root", type=Path, default=S23B)
    parser.add_argument("--s23c_root", type=Path, default=S23C)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
