#!/usr/bin/env python3
"""Merge S03 geometry with answer-free S05 NExT-QA semantic predictions."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = _thg.ROOT

S03_ROOT = (
    ROOT
    / "outputs/nextqa/s03_scene_graph_val_4996"
)

S04_MANIFEST = (
    ROOT
    / "outputs/nextqa/"
      "s04_positive_annotation_val_570/"
      "s04_nextqa_annotation_manifest.jsonl"
)

S05_ANNOTATIONS = (
    ROOT
    / "outputs/nextqa/"
      "s05_qwen3vl_annotation_val_570/"
      "full_570/"
      "s05_qwen3vl_annotations.json"
)

OUTPUT_ROOT = (
    ROOT
    / "outputs/nextqa/"
      "s06_predicted_graph_val_4996"
)

FIELD_TO_TYPE = {
    "visible_attributes": "visible_attribute",
    "emotion_segments": "emotion_segment",
    "action_segments": "action_segment",
    "interactions": "interaction",
    "intent_hypotheses": "intent_hypothesis",
}

KEEP_KEYS = (
    "node_id",
    "subject_node_id",
    "object_node_id",
    "start_ratio",
    "end_ratio",
    "evidence_ratios",
    "core_label",
    "free_description",
    "confidence",
)

FORBIDDEN_KEYS = {
    "answer",
    "final_answer",
    "solution",
    "correctness",
    "prediction",
    "prediction_set",
    "target",
    "target_answer",
    "ground_truth",
    "clean_list",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise RuntimeError(f"Non-object in {path}")
                rows.append(value)
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def forbidden_keys(value: Any) -> list[str]:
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


def semantic_claims(record: dict) -> list[dict]:
    annotation = record.get("annotation")
    if not isinstance(annotation, dict):
        raise RuntimeError(
            f"Invalid annotation root: {record.get('annotation_job_id')}"
        )

    claims = []

    for field, claim_type in FIELD_TO_TYPE.items():
        items = annotation.get(field, [])
        if not isinstance(items, list):
            raise RuntimeError(
                f"{record.get('annotation_job_id')}:{field} is not a list"
            )

        for item in items:
            if not isinstance(item, dict):
                continue

            temporal = {
                key: item[key]
                for key in KEEP_KEYS
                if key in item and item[key] is not None
            }

            claims.append({
                "claim_type": claim_type,
                "temporal_evidence": temporal,
            })

    return claims


def find_s03_graphs() -> dict[str, tuple[Path, dict]]:
    result = {}

    for path in sorted((S03_ROOT / "graphs").glob("*.json")):
        try:
            value = load_json(path)
        except Exception:
            continue

        if not isinstance(value, dict):
            continue

        sample_id = str(value.get("sample_id", "")).strip()
        if not sample_id:
            continue

        if "structured_evidence_text" not in value:
            continue

        if sample_id in result:
            raise RuntimeError(f"Duplicate S03 sample_id: {sample_id}")

        result[sample_id] = (path, value)

    return result


def main() -> None:
    jobs = load_jsonl(S04_MANIFEST)
    annotations = load_json(S05_ANNOTATIONS)

    if len(jobs) != 570:
        raise RuntimeError(f"Expected 570 S04 jobs, found {len(jobs)}")

    if not isinstance(annotations, list) or len(annotations) != 570:
        raise RuntimeError(
            f"Expected 570 S05 annotations, found "
            f"{len(annotations) if isinstance(annotations, list) else 'invalid'}"
        )

    invalid_annotations = [
        row.get("annotation_job_id")
        for row in annotations
        if not row.get("schema_valid")
    ]
    print(
        "S05 invalid annotations (geometry fallback):",
        len(invalid_annotations)
    )

    annotation_by_job = {
        str(row["annotation_job_id"]): row
        for row in annotations
    }
    if len(annotation_by_job) != 570:
        raise RuntimeError("Duplicate S05 annotation_job_id")

    sample_to_job = {}
    source_counts = Counter()

    for job in jobs:
        bad = forbidden_keys(job)
        if bad:
            raise RuntimeError(
                f"Forbidden S04 fields in "
                f"{job.get('annotation_job_id')}: {bad}"
            )

        for flag in (
            "benchmark_ground_truth_used",
            "benchmark_question_text_used",
            "benchmark_options_used",
            "benchmark_solution_used",
            "historical_prediction_used",
        ):
            if job.get(flag) is not False:
                raise RuntimeError(
                    f"{job.get('annotation_job_id')} has {flag} != False"
                )

        job_id = str(job["annotation_job_id"])
        if job_id not in annotation_by_job:
            raise RuntimeError(
                f"Missing S05 annotation for {job_id}"
            )

        source_counts[str(job.get("source_group"))] += 1

        for sample_id in job.get("sample_ids", []):
            sample_id = str(sample_id)
            if sample_id in sample_to_job:
                raise RuntimeError(
                    f"Duplicate sample mapping: {sample_id}"
                )
            sample_to_job[sample_id] = job_id

    if len(sample_to_job) != 4996:
        raise RuntimeError(
            f"Expected 4996 sample mappings, found "
            f"{len(sample_to_job)}"
        )

    s03_graphs = find_s03_graphs()

    if set(sample_to_job) != set(s03_graphs):
        missing = sorted(set(sample_to_job) - set(s03_graphs))
        extra = sorted(set(s03_graphs) - set(sample_to_job))
        raise RuntimeError(
            f"S03/S04 mismatch: missing={missing[:5]}, "
            f"extra={extra[:5]}"
        )

    output_graph_root = OUTPUT_ROOT / "graphs"
    output_graph_root.mkdir(parents=True, exist_ok=True)

    claim_counts = Counter()
    text_lengths = []
    written = 0
    fallback_samples = 0
    fallback_jobs = set()

    for sample_id in sorted(sample_to_job):
        job_id = sample_to_job[sample_id]
        annotation_record = annotation_by_job[job_id]
        annotation_valid = (
            annotation_record.get("schema_valid") is True
            and isinstance(annotation_record.get("annotation"), dict)
        )

        if annotation_valid:
            claims = semantic_claims(annotation_record)
        else:
            claims = []
            fallback_samples += 1
            fallback_jobs.add(job_id)

        for claim in claims:
            claim_counts[claim["claim_type"]] += 1

        old_path, old_graph = s03_graphs[sample_id]
        geometry = str(
            old_graph.get("structured_evidence_text") or ""
        ).strip()

        if not geometry:
            raise RuntimeError(
                f"Empty S03 geometry for {sample_id}"
            )

        semantic_lines = [
            json.dumps(
                claim,
                ensure_ascii=False,
                sort_keys=True,
            )
            for claim in claims
        ]

        sections = [
            "SAM3 geometric graph evidence:",
            geometry,
            "Predicted human-centric graph evidence:",
        ]

        if semantic_lines:
            sections.extend(semantic_lines)
        else:
            sections.append("No positive semantic claim was retained.")

        MAX_GRAPH_CHARS = 12000

        retained_claims = len(claims)
        omitted_claims = 0

        if annotation_valid:
            prefix = [
                "SAM3 geometric graph evidence:",
                geometry,
                "Predicted human-centric graph evidence:",
            ]

            if not semantic_lines:
                prefix.append(
                    "No positive semantic claim was retained."
                )

            combined_text = "\n".join(prefix).strip()

            retained_claims = 0

            for line in semantic_lines:
                candidate = combined_text + "\n" + line
                if len(candidate) <= MAX_GRAPH_CHARS:
                    combined_text = candidate
                    retained_claims += 1
                else:
                    omitted_claims += 1
        else:
            combined_text = geometry

        if len(combined_text) > MAX_GRAPH_CHARS:
            raise RuntimeError(
                f"Geometry/prefix exceeds graph limit: "
                f"{sample_id}, {len(combined_text)}"
            )

        new_graph = dict(old_graph)
        new_graph["schema_version"] = (
            "s06_s03_geometry_s05_semantics_v1"
        )
        new_graph["structured_evidence_text"] = combined_text
        new_graph["semantic_annotation_job_id"] = job_id
        new_graph["semantic_claim_count"] = retained_claims
        new_graph["semantic_claim_original_count"] = len(claims)
        new_graph["semantic_claim_omitted_count"] = omitted_claims
        new_graph["semantic_text_budget_chars"] = MAX_GRAPH_CHARS
        new_graph["semantic_claim_source"] = (
            "answer_free_qwen3vl_nextqa_prediction"
            if annotation_valid
            else "none_geometry_only_fallback"
        )
        new_graph["semantic_annotation_status"] = (
            "valid" if annotation_valid else "invalid"
        )
        new_graph["semantic_fallback"] = (
            "none" if annotation_valid else "geometry_only"
        )
        new_graph["semantic_validation_errors"] = (
            []
            if annotation_valid
            else annotation_record.get("validation_errors", [])
        )

        integrity = dict(
            new_graph.get("scientific_integrity")
            if isinstance(
                new_graph.get("scientific_integrity"),
                dict,
            )
            else {}
        )
        integrity.update({
            "ground_truth_used": False,
            "benchmark_question_text_used_for_semantics": False,
            "benchmark_options_used_for_semantics": False,
            "benchmark_answers_used": False,
            "historical_predictions_used": False,
            "semantic_claims_humanomniv2_verified": False,
        })
        new_graph["scientific_integrity"] = integrity

        bad = forbidden_keys(new_graph)
        if bad:
            raise RuntimeError(
                f"Forbidden graph fields for {sample_id}: {bad}"
            )

        relative = old_path.relative_to(S03_ROOT)

        if relative.parts and relative.parts[0] == "graphs":
            output_path = OUTPUT_ROOT / relative
        else:
            output_path = (
                output_graph_root / f"{sample_id}.json"
            )

        atomic_json(output_path, new_graph)
        text_lengths.append(len(combined_text))
        written += 1

    graph_paths = sorted(
        (OUTPUT_ROOT / "graphs").rglob("*.json")
    )

    if len(graph_paths) != 4996:
        raise RuntimeError(
            f"Expected 4996 output graphs, found "
            f"{len(graph_paths)}"
        )

    if fallback_jobs != set(invalid_annotations):
        raise RuntimeError(
            "Fallback coverage mismatch: "
            f"{sorted(fallback_jobs)} != {sorted(invalid_annotations)}"
        )

    if written != 4996:
        raise RuntimeError(f"Incomplete output: {written}/4996")

    protocol = {
        "stage": "S06",
        "schema_version": (
            "s06_s03_geometry_s05_semantics_v1"
        ),
        "status": "PASS",
        "video_jobs": len(jobs),
        "question_graphs": written,
        "s05_invalid_video_jobs": len(invalid_annotations),
        "geometry_only_video_jobs": len(fallback_jobs),
        "geometry_only_question_graphs": fallback_samples,
        "geometry_only_job_ids": sorted(fallback_jobs),
        "source_counts": dict(source_counts),
        "semantic_claim_counts": dict(claim_counts),
        "graph_characters_min": min(text_lengths),
        "graph_characters_max": max(text_lengths),
        "graph_characters_mean": (
            sum(text_lengths) / len(text_lengths)
        ),
        "maximum_graph_characters": 12000,
        "s03_root": str(S03_ROOT),
        "s04_manifest": str(S04_MANIFEST),
        "s04_manifest_sha256": sha256(S04_MANIFEST),
        "s05_annotations": str(S05_ANNOTATIONS),
        "s05_annotations_sha256": sha256(
            S05_ANNOTATIONS
        ),
        "benchmark_ground_truth_used": False,
        "benchmark_question_text_used_for_semantics": False,
        "benchmark_options_used_for_semantics": False,
        "benchmark_answers_used": False,
        "historical_predictions_used": False,
        "test_semantics_humanomniv2_verified": False,
    }

    atomic_json(
        OUTPUT_ROOT / "s06_protocol.json",
        protocol,
    )

    print("=" * 108)
    print("S06 PREDICTED NEXTQA GRAPH BUILD")
    print("=" * 108)
    print("Video jobs:", len(jobs))
    print("Question graphs:", written)
    print("S05 invalid video jobs:", len(invalid_annotations))
    print("Geometry-only video jobs:", len(fallback_jobs))
    print("Geometry-only question graphs:", fallback_samples)
    print("Source counts:", dict(source_counts))
    print("Semantic claim counts:", dict(claim_counts))
    print(
        "Graph characters min/mean/max:",
        min(text_lengths),
        "/",
        round(sum(text_lengths) / len(text_lengths), 2),
        "/",
        max(text_lengths),
    )
    print("Benchmark GT used: NO")
    print("Benchmark questions used for semantics: NO")
    print("Benchmark options used for semantics: NO")
    print("Historical predictions used: NO")
    print("FINAL_AUDIT: PASS")


if __name__ == "__main__":
    main()
