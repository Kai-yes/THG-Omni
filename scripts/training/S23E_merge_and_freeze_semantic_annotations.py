#!/usr/bin/env python3
"""Merge S23C/S23D annotations and freeze the format-valid corpus.

Selection order is fixed: original schema-valid -> deterministic repair ->
strict retry -> development-only retry-2. No semantic score or benchmark label
is consulted. Unresolved items are excluded after the predefined attempts.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from S23D_repair_and_prepare_retry import repair_times, validate_annotation


ROOT = _thg.ROOT
S23D = ROOT / "outputs/training/s23d_format_repair_v1"
OUTPUT = ROOT / "outputs/training/s23e_frozen_semantic_annotations_v1"
SPLITS = ("development", "train", "final_test")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_unique(rows, label):
    result = {}
    for row in rows:
        job_id = row.get("annotation_job_id")
        if not job_id or job_id in result:
            raise RuntimeError(f"Missing or duplicate annotation_job_id in {label}: {job_id}")
        result[job_id] = row
    return result


def validate_retry(row):
    if not isinstance(row, dict):
        return None, [], ["missing_retry_row"]
    annotation = row.get("annotation")
    if annotation is None:
        return None, [], ["unparsed_json"]
    annotation, actions = repair_times(annotation)
    errors = validate_annotation(annotation, set(row.get("track_nodes", [])))
    return annotation, actions, errors


def compact_selected(row, annotation, provenance, repair_actions, attempt_count):
    return {
        "annotation_job_id": row["annotation_job_id"],
        "split": row["split"],
        "video_key": row["video_key"],
        "source_group": row["source_group"],
        "track_nodes": row.get("track_nodes", []),
        "annotation": annotation,
        "selection_provenance": provenance,
        "format_repair_actions": repair_actions,
        "generation_attempt_count": attempt_count,
        "format_valid": True,
        "semantic_verification_status": "pending",
    }


def process_split(args, split):
    repaired_path = args.s23d_root / f"{split}_format_repaired.json"
    original_rows = load_json(repaired_path)
    original = index_unique(original_rows, f"{split} repaired")

    retry1_path = args.s23d_root / "retry_annotations" / f"{split}.json"
    retry1 = index_unique(load_json(retry1_path), f"{split} retry1") if retry1_path.exists() else {}

    retry2_path = args.s23d_root / "retry2_annotations" / f"{split}.json"
    retry2 = index_unique(load_json(retry2_path), f"{split} retry2") if retry2_path.exists() else {}
    if split != "development" and retry2:
        raise RuntimeError(f"Retry-2 is only permitted for development, found {split}")

    selected = []
    excluded = []
    provenance_counts = Counter()
    repair_counts = Counter()

    for job_id, base in original.items():
        if base.get("schema_valid"):
            annotation = base.get("annotation")
            selected_row = compact_selected(base, annotation, "original_schema_valid", [], 1)
        elif base.get("s23d_schema_valid"):
            actions = list(base.get("s23d_repair_actions", []))
            selected_row = compact_selected(
                base, base.get("annotation"), "deterministic_format_repair", actions, 1
            )
        else:
            annotation1, actions1, errors1 = validate_retry(retry1.get(job_id))
            if not errors1:
                selected_row = compact_selected(
                    retry1[job_id], annotation1, "strict_retry_1", actions1, 2
                )
            elif split == "development":
                annotation2, actions2, errors2 = validate_retry(retry2.get(job_id))
                if not errors2:
                    selected_row = compact_selected(
                        retry2[job_id], annotation2, "strict_retry_2", actions2, 3
                    )
                else:
                    selected_row = None
                    final_errors = errors2
                    attempts = 3
            else:
                selected_row = None
                final_errors = errors1
                attempts = 2

        if selected_row is not None:
            selected.append(selected_row)
            provenance_counts[selected_row["selection_provenance"]] += 1
            repair_counts.update(selected_row["format_repair_actions"])
        else:
            excluded.append({
                "annotation_job_id": job_id,
                "split": split,
                "video_key": base.get("video_key"),
                "exclusion_reason": "invalid_after_predefined_generation_attempts",
                "final_validation_errors": final_errors,
                "generation_attempt_count": attempts,
                "semantic_content_printed": False,
            })

    selected.sort(key=lambda x: x["annotation_job_id"])
    excluded.sort(key=lambda x: x["annotation_job_id"])
    if len(selected) + len(excluded) != len(original):
        raise RuntimeError(f"Accounting failure in {split}")
    return selected, excluded, dict(provenance_counts), dict(repair_counts)


def main(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    freeze = {
        "schema_version": "s23e.frozen_semantic_annotations.v1",
        "selection_rule": [
            "original_schema_valid",
            "deterministic_format_repair",
            "strict_retry_1",
            "development_only_strict_retry_2",
            "otherwise_exclude",
        ],
        "splits": {},
        "scientific_integrity": {
            "benchmark_ground_truth_used": False,
            "benchmark_questions_used": False,
            "benchmark_predictions_used": False,
            "semantic_quality_used_for_selection": False,
            "test_annotations_used_for_training": False,
            "semantic_verification_complete": False,
        },
    }
    video_sets = {}

    for split in SPLITS:
        selected, excluded, provenance, repairs = process_split(args, split)
        selected_path = args.output_dir / f"{split}_format_valid.jsonl"
        excluded_path = args.output_dir / f"{split}_excluded.jsonl"
        write_jsonl(selected_path, selected)
        write_jsonl(excluded_path, excluded)
        video_sets[split] = {x["video_key"] for x in selected}
        freeze["splits"][split] = {
            "format_valid": len(selected),
            "excluded": len(excluded),
            "selection_provenance": provenance,
            "post_retry_format_repairs": repairs,
            "format_valid_sha256": sha256(selected_path),
            "excluded_sha256": sha256(excluded_path),
        }

    train_dev_overlap = video_sets["train"] & video_sets["development"]
    training_test_overlap = (video_sets["train"] | video_sets["development"]) & video_sets["final_test"]
    checks = {
        "train_development_video_disjoint": not train_dev_overlap,
        "training_final_test_video_disjoint": not training_test_overlap,
        "all_splits_nonempty": all(video_sets[x] for x in SPLITS),
    }
    freeze["checks"] = checks
    freeze["train_development_overlap_count"] = len(train_dev_overlap)
    freeze["training_final_test_overlap_count"] = len(training_test_overlap)
    freeze_path = args.output_dir / "s23e_freeze_manifest.json"
    atomic_json(freeze_path, freeze)

    print("=" * 110)
    print("S23E — MERGED FORMAT-VALID ANNOTATION FREEZE")
    print("=" * 110)
    for split in SPLITS:
        item = freeze["splits"][split]
        print("-" * 110)
        print("split:", split)
        print("format_valid:", item["format_valid"])
        print("excluded:", item["excluded"])
        print("selection_provenance:", item["selection_provenance"])
        print("sha256:", item["format_valid_sha256"])
    print("-" * 110)
    print("Train/development overlap:", len(train_dev_overlap))
    print("Training/final-test overlap:", len(training_test_overlap))
    print("Semantic verification complete: NO")
    print("Benchmark GT / questions / predictions used: NO")
    print("Output:", args.output_dir.resolve())
    status = "PASS" if all(checks.values()) else "FAIL"
    print("FINAL_AUDIT:", status)
    if status != "PASS":
        raise SystemExit(1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s23d_root", type=Path, default=S23D)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
