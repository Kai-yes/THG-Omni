#!/usr/bin/env python3
"""Build a deterministic human-review package for S31B positive annotations.

This stage reads development annotations and package metadata only. It does not
read benchmark questions, options, answers, solutions, predictions, or final
test data, and it never modifies model annotations.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = _thg.ROOT
ANNOTATIONS = (
    ROOT
    / "outputs/training/s31b_qwen3vl_positive_annotation_pilot_v1"
    / "pilot_66/s31b_qwen3vl_annotations.json"
)
MANIFEST = (
    ROOT
    / "outputs/training/s23b_semantic_annotation_packages_v1"
    / "s23b_development_annotation_manifest.jsonl"
)
OUTPUT = (
    ROOT
    / "outputs/training/s31e_positive_annotation_human_review_v1"
)
SAMPLE_SIZE = 15
SELECTION_VERSION = "s31e_review_selection_v1"

SEMANTIC_FIELDS = (
    "visible_attributes",
    "emotion_segments",
    "action_segments",
    "interactions",
    "intent_hypotheses",
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"Non-object JSONL row at {path}:{line_number}")
            rows.append(value)
    return rows


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(*parts: Any) -> str:
    text = "|".join(str(part) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def declared_people(record: dict) -> list[str]:
    annotation = record.get("annotation")
    people = annotation.get("people", []) if isinstance(annotation, dict) else []
    return sorted(
        {
            str(item.get("node_id", "")).strip()
            for item in people
            if isinstance(item, dict) and str(item.get("node_id", "")).strip()
        }
    )


def candidate_people(record: dict) -> list[str]:
    values = record.get("candidate_nodes")
    if not isinstance(values, list):
        return []
    return sorted({str(value).strip() for value in values if str(value).strip()})


def annotation_list(record: dict, field: str) -> list[dict]:
    annotation = record.get("annotation")
    if not isinstance(annotation, dict):
        return []
    values = annotation.get(field)
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, dict)]


def feature_flags(record: dict) -> set[str]:
    flags = set()
    filters = record.get("conservative_filter_actions")
    if isinstance(filters, list) and filters:
        flags.add("conservative_filter")

    extra = set(declared_people(record)) - set(candidate_people(record))
    if extra:
        flags.add("new_person_node")

    interactions = annotation_list(record, "interactions")
    if len(declared_people(record)) >= 3 or len(interactions) >= 2:
        flags.add("multi_person_interaction")

    annotation = record.get("annotation")
    boundaries = annotation.get("shot_boundaries") if isinstance(annotation, dict) else None
    if isinstance(boundaries, list) and boundaries:
        flags.add("shot_transition")

    if str(record.get("dataset", "")).strip().lower() == "mer24":
        flags.add("mer24")
    else:
        flags.add("social_iq")
    return flags


def ordered_candidates(records: list[dict], flag: str) -> list[dict]:
    candidates = [record for record in records if flag in feature_flags(record)]
    return sorted(
        candidates,
        key=lambda record: stable_key(
            SELECTION_VERSION, flag, record.get("annotation_job_id", "")
        ),
    )


def select_records(records: list[dict], sample_size: int) -> list[dict]:
    """Select a deterministic, risk-focused review set without semantic values."""
    selected: list[dict] = []
    selected_ids: set[str] = set()
    reasons: dict[str, list[str]] = {}

    def add(record: dict, reason: str) -> bool:
        job_id = str(record.get("annotation_job_id", "")).strip()
        if not job_id:
            return False
        reasons.setdefault(job_id, [])
        if reason not in reasons[job_id]:
            reasons[job_id].append(reason)
        if job_id in selected_ids:
            return False
        if len(selected) >= sample_size:
            return False
        selected.append(record)
        selected_ids.add(job_id)
        return True

    # All conservatively filtered videos are reviewed first.
    for record in ordered_candidates(records, "conservative_filter"):
        add(record, "conservative_filter")

    quotas = (
        ("new_person_node", 4),
        ("multi_person_interaction", 4),
        ("shot_transition", 2),
    )
    for flag, target in quotas:
        already = sum(flag in feature_flags(record) for record in selected)
        for record in ordered_candidates(records, flag):
            if already >= target or len(selected) >= sample_size:
                break
            if add(record, flag):
                already += 1

    # Require at least two MER24 videos if available.
    mer24_count = sum("mer24" in feature_flags(record) for record in selected)
    for record in ordered_candidates(records, "mer24"):
        if mer24_count >= 2 or len(selected) >= sample_size:
            break
        if add(record, "mer24"):
            mer24_count += 1

    # Fill remaining slots with deterministic coverage-oriented ordering.
    remaining = sorted(
        records,
        key=lambda record: stable_key(
            SELECTION_VERSION, "fill", record.get("annotation_job_id", "")
        ),
    )
    for record in remaining:
        if len(selected) >= sample_size:
            break
        add(record, "deterministic_fill")

    if len(selected) != sample_size:
        raise RuntimeError(
            f"Could select only {len(selected)} of requested {sample_size} records"
        )

    # Attach every applicable risk flag, not only the flag that selected the row.
    for record in selected:
        job_id = str(record["annotation_job_id"])
        for flag in sorted(feature_flags(record)):
            if flag not in reasons[job_id]:
                reasons[job_id].append(flag)
        record["_s31e_selection_reasons"] = reasons[job_id]
    return selected


def resolve_path(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    path = Path(text)
    return str(path if path.is_absolute() else (ROOT / path).resolve())


def semantic_text(item: dict, field: str) -> str:
    """Return the human-readable claim value for the private review CSV."""
    if field == "visible_attributes":
        value = item.get("attribute_value")
        if value is None:
            value = item.get("free_description", item.get("core_label"))
        return str(value or "").strip()
    value = item.get("free_description")
    if value is None:
        value = item.get("core_label")
    return str(value or "").strip()


def video_rows(selected: list[dict], packages: dict[str, dict]) -> list[dict]:
    rows = []
    for order, record in enumerate(selected, 1):
        job_id = str(record["annotation_job_id"])
        package = packages[job_id]
        annotation = record.get("annotation")
        annotation = annotation if isinstance(annotation, dict) else {}
        extra_nodes = sorted(set(declared_people(record)) - set(candidate_people(record)))
        counts = {
            field: len(annotation_list(record, field)) for field in SEMANTIC_FIELDS
        }
        rows.append(
            {
                "review_order": order,
                "annotation_job_id": job_id,
                "dataset": record.get("dataset", ""),
                "video_key": record.get("video_key", package.get("video_key", "")),
                "video_path": resolve_path(package.get("video_path")),
                "contact_sheet_path": resolve_path(package.get("contact_sheet_path")),
                "selection_reasons": compact(record["_s31e_selection_reasons"]),
                "candidate_nodes": compact(candidate_people(record)),
                "declared_people": compact(declared_people(record)),
                "new_person_nodes": compact(extra_nodes),
                "claim_counts": compact(counts),
                "shot_boundaries": compact(annotation.get("shot_boundaries", [])),
                "format_repair_actions": compact(
                    record.get("format_repair_actions", [])
                ),
                "conservative_filter_actions": compact(
                    record.get("conservative_filter_actions", [])
                ),
                "video_checked": "",
                "person_identity_correct": "",
                "camera_transition_checked": "",
                "temporal_consistency_correct": "",
                "overall_accept": "",
                "notes": "",
            }
        )
    return rows


def claim_rows(selected: list[dict], packages: dict[str, dict]) -> list[dict]:
    rows = []
    claim_number = 0
    for video_order, record in enumerate(selected, 1):
        job_id = str(record["annotation_job_id"])
        package = packages[job_id]
        annotation = record.get("annotation")
        annotation = annotation if isinstance(annotation, dict) else {}

        for index, item in enumerate(annotation.get("people", [])):
            if not isinstance(item, dict):
                continue
            claim_number += 1
            rows.append(
                {
                    "review_id": f"s31e_{claim_number:04d}",
                    "video_review_order": video_order,
                    "annotation_job_id": job_id,
                    "dataset": record.get("dataset", ""),
                    "video_key": record.get("video_key", package.get("video_key", "")),
                    "video_path": resolve_path(package.get("video_path")),
                    "contact_sheet_path": resolve_path(package.get("contact_sheet_path")),
                    "claim_type": "person_declaration",
                    "claim_index": index,
                    "subject_node_id": str(item.get("node_id", "")),
                    "object_node_id": "",
                    "semantic_value": str(
                        item.get("description", item.get("free_description", ""))
                    ),
                    "start_ratio": "",
                    "end_ratio": "",
                    "evidence_ratios": "",
                    "confidence": str(item.get("confidence", "")),
                    "person_binding_correct": "",
                    "time_interval_correct": "N/A",
                    "visually_supported": "",
                    "label_or_description_correct": "",
                    "camera_transition_issue": "N/A",
                    "accept": "",
                    "notes": "",
                }
            )

        for field in SEMANTIC_FIELDS:
            for index, item in enumerate(annotation_list(record, field)):
                claim_number += 1
                if field == "interactions":
                    subject = str(item.get("subject_node_id", ""))
                    obj = str(item.get("object_node_id", ""))
                else:
                    subject = str(item.get("node_id", ""))
                    obj = ""
                rows.append(
                    {
                        "review_id": f"s31e_{claim_number:04d}",
                        "video_review_order": video_order,
                        "annotation_job_id": job_id,
                        "dataset": record.get("dataset", ""),
                        "video_key": record.get(
                            "video_key", package.get("video_key", "")
                        ),
                        "video_path": resolve_path(package.get("video_path")),
                        "contact_sheet_path": resolve_path(
                            package.get("contact_sheet_path")
                        ),
                        "claim_type": field,
                        "claim_index": index,
                        "subject_node_id": subject,
                        "object_node_id": obj,
                        "semantic_value": semantic_text(item, field),
                        "start_ratio": item.get("start_ratio", ""),
                        "end_ratio": item.get("end_ratio", ""),
                        "evidence_ratios": compact(item.get("evidence_ratios", [])),
                        "confidence": str(item.get("confidence", "")),
                        "person_binding_correct": "",
                        "time_interval_correct": "",
                        "visually_supported": "",
                        "label_or_description_correct": "",
                        "camera_transition_issue": "",
                        "accept": "",
                        "notes": "",
                    }
                )
    return rows


VIDEO_FIELDS = [
    "review_order",
    "annotation_job_id",
    "dataset",
    "video_key",
    "video_path",
    "contact_sheet_path",
    "selection_reasons",
    "candidate_nodes",
    "declared_people",
    "new_person_nodes",
    "claim_counts",
    "shot_boundaries",
    "format_repair_actions",
    "conservative_filter_actions",
    "video_checked",
    "person_identity_correct",
    "camera_transition_checked",
    "temporal_consistency_correct",
    "overall_accept",
    "notes",
]

CLAIM_FIELDS = [
    "review_id",
    "video_review_order",
    "annotation_job_id",
    "dataset",
    "video_key",
    "video_path",
    "contact_sheet_path",
    "claim_type",
    "claim_index",
    "subject_node_id",
    "object_node_id",
    "semantic_value",
    "start_ratio",
    "end_ratio",
    "evidence_ratios",
    "confidence",
    "person_binding_correct",
    "time_interval_correct",
    "visually_supported",
    "label_or_description_correct",
    "camera_transition_issue",
    "accept",
    "notes",
]


def main(args: argparse.Namespace) -> None:
    if args.sample_size < 1:
        raise RuntimeError("--sample_size must be positive")
    if not args.annotations.is_file():
        raise RuntimeError(f"Missing annotations: {args.annotations}")
    if not args.manifest.is_file():
        raise RuntimeError(f"Missing development manifest: {args.manifest}")

    records = load_json(args.annotations)
    if not isinstance(records, list):
        raise RuntimeError("S31B annotations must be a JSON list")
    if len(records) != 66:
        raise RuntimeError(f"Expected 66 S31B development records, found {len(records)}")
    if any(not isinstance(record, dict) for record in records):
        raise RuntimeError("S31B annotation list contains a non-object row")
    if any(not record.get("schema_valid") for record in records):
        raise RuntimeError("All S31B records must be schema-valid before human review")

    packages_list = load_jsonl(args.manifest)
    packages = {
        str(row.get("annotation_job_id", "")): row for row in packages_list
    }
    missing_packages = sorted(
        str(record.get("annotation_job_id", ""))
        for record in records
        if str(record.get("annotation_job_id", "")) not in packages
    )
    if missing_packages:
        raise RuntimeError(f"Missing package metadata for {missing_packages[:5]}")

    video_path = args.output / f"s31e_review_videos_{args.sample_size}.csv"
    claim_path = args.output / f"s31e_review_claims_{args.sample_size}.csv"
    audit_path = args.output / "s31e_review_selection_audit.json"
    existing = [path for path in (video_path, claim_path) if path.exists()]
    if existing and not args.overwrite:
        raise RuntimeError(
            "Review CSV already exists; refusing to overwrite possible human work: "
            + ", ".join(map(str, existing))
        )

    selected = select_records(records, args.sample_size)
    videos = video_rows(selected, packages)
    claims = claim_rows(selected, packages)
    write_csv(video_path, VIDEO_FIELDS, videos)
    write_csv(claim_path, CLAIM_FIELDS, claims)

    reason_counts = Counter()
    for record in selected:
        reason_counts.update(record["_s31e_selection_reasons"])
    audit = {
        "status": "PASS",
        "selection_version": SELECTION_VERSION,
        "source_annotations": str(args.annotations),
        "source_annotations_sha256": sha256(args.annotations),
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": sha256(args.manifest),
        "split": "development",
        "source_records": len(records),
        "selected_videos": len(selected),
        "claim_review_rows": len(claims),
        "dataset_counts": dict(Counter(str(row["dataset"]) for row in videos)),
        "selection_reason_counts": dict(reason_counts),
        "selected_ids": [str(record["annotation_job_id"]) for record in selected],
        "annotations_modified": False,
        "final_test_loaded": False,
        "benchmark_questions_options_answers_read": False,
        "human_review_required": True,
        "video_review_csv": str(video_path),
        "claim_review_csv": str(claim_path),
    }
    atomic_json(audit_path, audit)

    print("S31E POSITIVE ANNOTATION HUMAN-REVIEW PACKAGE")
    print("=" * 108)
    print("Source development records:", len(records))
    print("Selected videos:", len(selected))
    print("Dataset counts:", audit["dataset_counts"])
    print("Selection reason counts:", audit["selection_reason_counts"])
    print("Claim review rows:", len(claims))
    print("Annotations modified: NO")
    print("Final test loaded: NO")
    print("Benchmark questions/options/answers read: NO")
    print("Video review CSV:", video_path)
    print("Claim review CSV:", claim_path)
    print("Selection audit:", audit_path)
    print("Human review completed: NO")
    print("Semantic contents printed: NO")
    print("FINAL_AUDIT: PASS")
    print("=" * 108)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--sample_size", type=int, default=SAMPLE_SIZE)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing blank review CSVs. Never use after human editing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
