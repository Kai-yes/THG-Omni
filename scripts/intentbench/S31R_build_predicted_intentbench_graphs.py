#!/usr/bin/env python3
"""Merge S19 geometry with answer-free S31Q semantic predictions."""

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

S19_ROOT = (
    ROOT
    / "outputs/intentbench/s19_scene_graph_v1"
)

S31P_MANIFEST = (
    ROOT
    / "outputs/intentbench/"
      "s31p_positive_annotation_packages_v1/"
      "s31p_intentbench_annotation_manifest.jsonl"
)

S31Q_ANNOTATIONS = (
    ROOT
    / "outputs/intentbench/"
      "s31q_qwen3vl_positive_annotation_v1/"
      "formal_632/"
      "s31q_qwen3vl_annotations.json"
)

OUTPUT_ROOT = (
    ROOT
    / "outputs/intentbench/"
      "s31r_predicted_graph_v1"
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


def find_s19_graphs() -> dict[str, tuple[Path, dict]]:
    result = {}

    for path in sorted(S19_ROOT.rglob("*.json")):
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
            raise RuntimeError(f"Duplicate S19 sample_id: {sample_id}")

        result[sample_id] = (path, value)

    return result


def main() -> None:
    jobs = load_jsonl(S31P_MANIFEST)
    annotations = load_json(S31Q_ANNOTATIONS)

    if len(jobs) != 632:
        raise RuntimeError(f"Expected 632 S31P jobs, found {len(jobs)}")

    if not isinstance(annotations, list) or len(annotations) != 632:
        raise RuntimeError(
            f"Expected 632 S31Q annotations, found "
            f"{len(annotations) if isinstance(annotations, list) else 'invalid'}"
        )

    invalid_annotations = [
        row.get("annotation_job_id")
        for row in annotations
        if not row.get("schema_valid")
    ]
    if invalid_annotations:
        raise RuntimeError(
            f"S31Q contains invalid annotations: {invalid_annotations}"
        )

    annotation_by_job = {
        str(row["annotation_job_id"]): row
        for row in annotations
    }
    if len(annotation_by_job) != 632:
        raise RuntimeError("Duplicate S31Q annotation_job_id")

    sample_to_job = {}
    source_counts = Counter()

    for job in jobs:
        bad = forbidden_keys(job)
        if bad:
            raise RuntimeError(
                f"Forbidden S31P fields in "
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
                f"Missing S31Q annotation for {job_id}"
            )

        source_counts[str(job.get("source_group"))] += 1

        for sample_id in job.get("sample_ids", []):
            sample_id = str(sample_id)
            if sample_id in sample_to_job:
                raise RuntimeError(
                    f"Duplicate sample mapping: {sample_id}"
                )
            sample_to_job[sample_id] = job_id

    if len(sample_to_job) != 2688:
        raise RuntimeError(
            f"Expected 2688 sample mappings, found "
            f"{len(sample_to_job)}"
        )

    from scripts.intentbench.S19_build_intentbench_scene_graph import (
        DEFAULT_MANIFEST, aligned_rows, sample_id_of,
    )
    expected = {sample_id_of(r) for r in aligned_rows(load_json(DEFAULT_MANIFEST))}
    if set(sample_to_job) != expected:
        raise ValueError("Unexpected evaluation split. Build S19 with --aligned.")
    s19_graphs = find_s19_graphs()

    if set(sample_to_job) != set(s19_graphs):
        missing = sorted(set(sample_to_job) - set(s19_graphs))
        extra = sorted(set(s19_graphs) - set(sample_to_job))
        raise RuntimeError(
            f"S19/S31P mismatch: missing={missing[:5]}, "
            f"extra={extra[:5]}"
        )

    output_graph_root = OUTPUT_ROOT / "graphs"
    output_graph_root.mkdir(parents=True, exist_ok=True)

    claim_counts = Counter()
    text_lengths = []
    written = 0

    for sample_id in sorted(sample_to_job):
        job_id = sample_to_job[sample_id]
        annotation_record = annotation_by_job[job_id]
        claims = semantic_claims(annotation_record)

        for claim in claims:
            claim_counts[claim["claim_type"]] += 1

        old_path, old_graph = s19_graphs[sample_id]
        geometry = str(
            old_graph.get("structured_evidence_text") or ""
        ).strip()

        if not geometry:
            raise RuntimeError(
                f"Empty S19 geometry for {sample_id}"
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

        combined_text = "\n".join(sections).strip()

        if len(combined_text) > 12000:
            raise RuntimeError(
                f"Graph exceeds S20 limit for {sample_id}: "
                f"{len(combined_text)} characters"
            )

        new_graph = dict(old_graph)
        new_graph["schema_version"] = (
            "s31r_s19_geometry_s31q_semantics_v1"
        )
        new_graph["structured_evidence_text"] = combined_text
        new_graph["semantic_annotation_job_id"] = job_id
        new_graph["semantic_claim_count"] = len(claims)
        new_graph["semantic_claim_source"] = (
            "answer_free_qwen3vl_test_prediction"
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

        relative = old_path.relative_to(S19_ROOT)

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

    if len(graph_paths) != 2688:
        raise RuntimeError(
            f"Expected 2688 output graphs, found "
            f"{len(graph_paths)}"
        )

    protocol = {
        "stage": "S31R",
        "schema_version": (
            "s31r_s19_geometry_s31q_semantics_v1"
        ),
        "status": "PASS",
        "video_jobs": len(jobs),
        "question_graphs": written,
        "source_counts": dict(source_counts),
        "semantic_claim_counts": dict(claim_counts),
        "graph_characters_min": min(text_lengths),
        "graph_characters_max": max(text_lengths),
        "graph_characters_mean": (
            sum(text_lengths) / len(text_lengths)
        ),
        "maximum_graph_characters": 12000,
        "s19_root": str(S19_ROOT),
        "s31p_manifest": str(S31P_MANIFEST),
        "s31p_manifest_sha256": sha256(S31P_MANIFEST),
        "s31q_annotations": str(S31Q_ANNOTATIONS),
        "s31q_annotations_sha256": sha256(
            S31Q_ANNOTATIONS
        ),
        "benchmark_ground_truth_used": False,
        "benchmark_question_text_used_for_semantics": False,
        "benchmark_options_used_for_semantics": False,
        "benchmark_answers_used": False,
        "historical_predictions_used": False,
        "test_semantics_humanomniv2_verified": False,
    }

    atomic_json(
        OUTPUT_ROOT / "s31r_protocol.json",
        protocol,
    )

    # S20 and S31V expect a separate coverage record at the graph root.
    if {p.stem for p in graph_paths} != expected or written != len(expected):
        raise ValueError("S31R graph files differ from the aligned split")
    report = OUTPUT_ROOT / "s19_exclusion_aware_audit.json"
    coverage = {
        "schema_version": "release_s31r_alignment_v1",
        "excluded_sample_ids": ["IntentBench_002675"], "question_graphs": written,
        "s31r_protocol_sha256": sha256(OUTPUT_ROOT / "s31r_protocol.json"),
    }
    if not report.exists() or json.loads(report.read_text()).get("schema_version") == coverage["schema_version"]:
        atomic_json(report, coverage)
    print("=" * 108)
    print("S31R PREDICTED INTENTBENCH GRAPH BUILD")
    print("=" * 108)
    print("Video jobs:", len(jobs))
    print("Question graphs:", written)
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
