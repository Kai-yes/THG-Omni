#!/usr/bin/env python3
"""Build deterministic dataset-stratified shuffled graph control."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = _thg.ROOT

MANIFEST = (
    ROOT
    / "outputs/intentbench/"
      "s31p_positive_annotation_packages_v1/"
      "s31p_intentbench_annotation_manifest.jsonl"
)

SOURCE_ROOT = (
    ROOT
    / "outputs/intentbench/"
      "s31r_predicted_graph_v1"
)

OUTPUT_ROOT = (
    ROOT
    / "outputs/intentbench/"
      "s31v_shuffled_graph_v1"
)

SEED = 20260923


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def graph_index(root):
    result = {}

    for path in sorted((root / "graphs").rglob("*.json")):
        value = load_json(path)
        sample_id = str(value.get("sample_id", "")).strip()

        if not sample_id:
            raise RuntimeError(
                f"Missing sample_id: {path}"
            )
        if sample_id in result:
            raise RuntimeError(
                f"Duplicate graph: {sample_id}"
            )

        result[sample_id] = (path, value)

    return result


def main():
    jobs = load_jsonl(MANIFEST)
    source_graphs = graph_index(SOURCE_ROOT)

    if len(jobs) != 632:
        raise RuntimeError(
            f"Expected 632 jobs, found {len(jobs)}"
        )
    if len(source_graphs) != 2688:
        raise RuntimeError(
            f"Expected 2688 graphs, found "
            f"{len(source_graphs)}"
        )

    groups = defaultdict(list)

    for job in jobs:
        dataset = str(job.get("source_group"))
        groups[dataset].append(job)

    donor_by_job = {}

    for dataset, group in sorted(groups.items()):
        ordered = sorted(
            group,
            key=lambda row: hashlib.sha256(
                (
                    f"S31V|{SEED}|{dataset}|"
                    f"{row['annotation_job_id']}"
                ).encode("utf-8")
            ).hexdigest(),
        )

        if len(ordered) < 2:
            raise RuntimeError(
                f"Cannot shuffle dataset {dataset}"
            )

        # A one-position cyclic shift is a deterministic derangement.
        for index, target in enumerate(ordered):
            donor = ordered[(index + 1) % len(ordered)]

            if (
                donor["annotation_job_id"]
                == target["annotation_job_id"]
            ):
                raise RuntimeError(
                    "Shuffle produced self mapping"
                )

            if donor["video_key"] == target["video_key"]:
                raise RuntimeError(
                    "Shuffle retained the same video"
                )

            donor_by_job[
                str(target["annotation_job_id"])
            ] = donor

    written = 0
    mapping_rows = []

    for target_job in jobs:
        target_job_id = str(
            target_job["annotation_job_id"]
        )
        donor_job = donor_by_job[target_job_id]

        target_ids = [
            str(value)
            for value in target_job.get("sample_ids", [])
        ]
        donor_ids = [
            str(value)
            for value in donor_job.get("sample_ids", [])
        ]

        if not target_ids or not donor_ids:
            raise RuntimeError(
                f"Empty sample list: {target_job_id}"
            )

        for position, target_id in enumerate(target_ids):
            donor_id = donor_ids[
                position % len(donor_ids)
            ]

            target_path, target_graph = (
                source_graphs[target_id]
            )
            _, donor_graph = source_graphs[donor_id]

            shuffled = dict(target_graph)
            shuffled["structured_evidence_text"] = str(
                donor_graph["structured_evidence_text"]
            )
            shuffled["shuffled_graph_control"] = {
                "enabled": True,
                "seed": SEED,
                "target_annotation_job_id": target_job_id,
                "donor_annotation_job_id": (
                    donor_job["annotation_job_id"]
                ),
                "target_video_key": (
                    target_job["video_key"]
                ),
                "donor_video_key": donor_job["video_key"],
                "donor_sample_id": donor_id,
                "same_dataset": True,
                "same_video": False,
                "ground_truth_used": False,
            }

            relative = target_path.relative_to(
                SOURCE_ROOT
            )
            output_path = OUTPUT_ROOT / relative
            atomic_json(output_path, shuffled)

            mapping_rows.append({
                "target_sample_id": target_id,
                "donor_sample_id": donor_id,
                "target_video_key": target_job["video_key"],
                "donor_video_key": donor_job["video_key"],
                "dataset": target_job["source_group"],
            })
            written += 1

    if written != 2688:
        raise RuntimeError(
            f"Expected 2688 shuffled graphs, got {written}"
        )

    atomic_json(
        OUTPUT_ROOT / "s31v_shuffle_mapping.json",
        mapping_rows,
    )

    source_audit = (
        SOURCE_ROOT
        / "s19_exclusion_aware_audit.json"
    )

    audit = {
        "schema_version": "s31v_shuffled_graph_audit_v1",
        "status": "PASS",
        "eligible_rows": 2688,
        "excluded_rows": 1,
        "excluded_sample_ids": [
            "IntentBench_002675"
        ],
        "shuffle_seed": SEED,
        "shuffle_scope": "within_dataset_across_videos",
        "self_video_mappings": 0,
        "source_graph_root": str(SOURCE_ROOT),
        "source_audit_sha256": sha256(source_audit),
        "mapping_sha256": sha256(
            OUTPUT_ROOT / "s31v_shuffle_mapping.json"
        ),
        "benchmark_ground_truth_used": False,
        "benchmark_answers_used": False,
        "historical_predictions_used": False,
    }

    atomic_json(
        OUTPUT_ROOT / "s19_exclusion_aware_audit.json",
        audit,
    )

    print("=" * 100)
    print("S31V SHUFFLED GRAPH CONTROL")
    print("=" * 100)
    print("Graphs:", written)
    print(
        "Datasets:",
        {
            key: len(value)
            for key, value in groups.items()
        },
    )
    print("Self-video mappings: 0")
    print("Ground truth used: NO")
    print("FINAL_AUDIT: PASS")


if __name__ == "__main__":
    main()
