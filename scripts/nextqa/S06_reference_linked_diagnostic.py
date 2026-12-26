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
    / "outputs/nextqa/s03_scene_graph_test_8564"
)

S04_MANIFEST = (
    ROOT
    / "outputs/nextqa/"
      "s04_positive_annotation_test_1000/"
      "s04_nextqa_annotation_manifest.jsonl"
)

S05_ANNOTATIONS = (
    ROOT
    / "outputs/nextqa/"
      "s05_qwen3vl_annotation_test_1000/"
      "full_1000/"
      "s05_qwen3vl_annotations.json"
)

OUTPUT_ROOT = ROOT / "outputs/nextqa/s06_reference_linked_v2"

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



def attach_cached_reference_tracks(old_graph, claims, geometry):
    import copy
    import math
    global _reference_track_cache
    if "_reference_track_cache" not in globals():
        _reference_track_cache = {}
    task = str(old_graph["grounding_task_id"])
    if Path(task).name != task:
        raise RuntimeError("Invalid grounding task identifier")
    cache_path = S03_ROOT/"grounding"/(task+".json")
    if task not in _reference_track_cache:
        _reference_track_cache[task] = (
            load_json(cache_path), sha256(cache_path))
    grounding, cache_hash = _reference_track_cache[task]
    groups = {}
    for track in grounding.get("tracks", []):
        groups.setdefault(str(track.get("track_name", "")), []).append(track)
    scene = copy.deepcopy(old_graph["scene_graph"])
    nodes = {str(n["node_id"]): n for n in scene["nodes"]}
    if len(nodes) != len(scene["nodes"]):
        raise RuntimeError("Duplicate existing graph node IDs")

    def points(items):
        result = []
        for item in items:
            box, frame = item.get("bbox"), item.get("frame")
            if (type(frame) not in (int, float)
                    or not math.isfinite(frame)
                    or frame < 0 or int(frame) != frame):
                continue
            if (not isinstance(box, (list, tuple)) or len(box) != 4
                    or not all(type(x) in (int, float)
                               and math.isfinite(x) for x in box)
                    or box[0] >= box[2] or box[1] >= box[3]):
                continue
            p = copy.deepcopy(item)
            p["center"] = p.get("center") or [
                (box[0]+box[2])/2, (box[1]+box[3])/2]
            result.append(p)
        return result

    references = sorted({
        str(e[key])
        for c in claims for e in [c["temporal_evidence"]]
        for key in ("node_id", "subject_node_id", "object_node_id")
        if e.get(key) is not None
    })
    links, added = {}, []
    for ref in references:
        node = nodes.get(ref)
        status = "unresolved"
        if (node and node.get("node_type") == "person"
                and points(node.get("trajectory", []))):
            status = "question_view"
        elif len(groups.get(ref, [])) == 1:
            track = groups[ref][0]
            trajectory = points(track.get("objects", []))
            if trajectory and (
                    node is None or node.get("node_type") == "person"):
                if node is not None:
                    scene["nodes"].remove(node)
                temporal = dict(
                    first_frame=min(p["frame"] for p in trajectory),
                    last_frame=max(p["frame"] for p in trajectory),
                    num_frames=len(trajectory),
                    coverage_ratio=track.get("coverage_ratio"))
                node = dict(
                    node_id=ref, node_type="person",
                    category=track.get("prompt", "person"),
                    semantic_category="person",
                    trajectory=trajectory, temporal_info=temporal,
                    trace_source=dict(
                        grounding_task_id=task,
                        source_track_name=ref,
                        cache_sha256=cache_hash,
                        visual_identity_verified=False))
                scene["nodes"].append(node)
                nodes[ref] = node
                added.append(ref)
                status = "full_cache_added"
        links[ref] = dict(
            semantic_reference_id=ref,
            graph_node_id=ref if status != "unresolved" else None,
            source_track_name=ref if status != "unresolved" else None,
            grounding_task_id=task,
            source_cache_sha256=cache_hash,
            resolution=status,
            visual_identity_verified=False)

    lines = [
        line for line in geometry.splitlines()
        if not any(line.startswith("- "+ref+" (") for ref in added)
    ]
    for ref in added:
        node = nodes[ref]
        t = node["temporal_info"]
        lines.append(
            f"- {ref} ({node['category']}): observed in "
            f"{t['num_frames']} sampled frames; "
            f"coverage={t['coverage_ratio']}.")
        if "scene_1" in nodes:
            scene.setdefault("relations", []).append(dict(
                subject=ref, relation="located_in", object="scene_1",
                evidence=dict(source="cached_track_presence")))
            lines.append(f"- ({ref}, located_in, scene_1)")
    return scene, "\n".join(lines), links


def main() -> None:
    jobs = load_jsonl(S04_MANIFEST)
    annotations = load_json(S05_ANNOTATIONS)

    if len(jobs) != 1000:
        raise RuntimeError(f"Expected 1000 S04 jobs, found {len(jobs)}")

    if not isinstance(annotations, list) or len(annotations) != 1000:
        raise RuntimeError(
            f"Expected 1000 S05 annotations, found "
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
    if len(annotation_by_job) != 1000:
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

    if len(sample_to_job) != 8564:
        raise RuntimeError(
            f"Expected 8564 sample mappings, found "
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
    reference_link_counts = Counter()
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

        linked_scene, geometry, reference_links = attach_cached_reference_tracks(old_graph, claims, geometry)

        # frozen_claims_from_original_s06
        legacy_path = ROOT / "outputs/nextqa/s06_predicted_graph_test_8564/graphs" / (sample_id + ".json")
        legacy_graph = load_json(legacy_path)
        frozen_claims = [
            json.loads(line)
            for line in legacy_graph["structured_evidence_text"].splitlines()
            if line.lstrip().startswith("{")
        ]
        source_set = Counter(json.dumps(c, sort_keys=True) for c in claims)
        frozen_set = Counter(json.dumps(c, sort_keys=True) for c in frozen_claims)
        if frozen_set - source_set:
            raise RuntimeError(f"Frozen claims differ from source annotations: {sample_id}")
        semantic_lines = [
            json.dumps(c, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for c in frozen_claims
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
        omitted_claims = len(claims) - len(frozen_claims)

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
                    raise RuntimeError(f"Frozen claims exceed graph budget: {sample_id}")
        else:
            combined_text = geometry

        if len(combined_text) > MAX_GRAPH_CHARS:
            raise RuntimeError(
                f"Geometry/prefix exceeds graph limit: "
                f"{sample_id}, {len(combined_text)}"
            )

        new_graph = dict(old_graph)
        new_graph['scene_graph'] = linked_scene
        new_graph['participant_track_bindings'] = reference_links
        local_links = Counter()
        for evidence_line in combined_text.splitlines():
            if evidence_line.lstrip().startswith('{'):
                evidence = json.loads(evidence_line)['temporal_evidence']
                for role in ('node_id', 'subject_node_id', 'object_node_id'):
                    if evidence.get(role) is not None:
                        local_links[reference_links[str(evidence[role])]['resolution']] += 1
        new_graph['reference_link_counts'] = dict(local_links)
        reference_link_counts.update(local_links)
        new_graph["schema_version"] = (
            "s06_s03_geometry_s05_semantics_linked_v2"
        )
        new_graph["structured_evidence_text"] = combined_text
        new_graph["semantic_annotation_job_id"] = job_id
        if retained_claims != len(frozen_claims):
            raise RuntimeError(f"Frozen claim count mismatch: {sample_id}")
        new_graph["semantic_claim_count"] = retained_claims
        new_graph["semantic_claim_set_frozen_from"] = str(legacy_path)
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

    if len(graph_paths) != 8564:
        raise RuntimeError(
            f"Expected 8564 output graphs, found "
            f"{len(graph_paths)}"
        )

    if fallback_jobs != set(invalid_annotations):
        raise RuntimeError(
            "Fallback coverage mismatch: "
            f"{sorted(fallback_jobs)} != {sorted(invalid_annotations)}"
        )

    if written != 8564:
        raise RuntimeError(f"Incomplete output: {written}/8564")

    protocol = {
        "stage": "S06",
        "semantic_claim_set_policy": "preserve_original_s06_retained_claims",
        "semantic_serialization": "compact_JSON_same_fields_and_values",
        "reference_link_counts": dict(reference_link_counts),
        "reference_link_interpretation": "Source-track resolution, not visual identity accuracy",
        "schema_version": (
            "s06_s03_geometry_s05_semantics_linked_v2"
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
    print("Reference link counts:", dict(reference_link_counts))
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
