#!/usr/bin/env python3

import csv
import json
import random
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "outputs/intentbench"
    / "s31r_predicted_graph_v1/graphs"
)

OUTPUT = (
    ROOT / "outputs/intentbench"
    / "s31as_identity_link_audit_v1"
)

MARKER = "Predicted human-centric graph evidence:"


def get_claims(text):
    before, marker, after = text.partition(MARKER)

    if not marker:
        raise ValueError("Missing semantic evidence marker")

    claims = []

    for line in after.splitlines():
        line = line.strip()

        if not line or not line.startswith("{"):
            continue

        claims.append(json.loads(line))

    return claims


def main():
    files = sorted(SOURCE.glob("*.json"))

    if not files:
        raise RuntimeError("No S31R graph files found")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    records = []
    review_groups = defaultdict(list)
    summary = defaultdict(Counter)

    for path in files:
        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        sample_id = data["sample_id"]
        dataset = data["dataset"]
        graph = data["scene_graph"]

        nodes = graph.get("nodes", [])

        person_nodes = [
            node for node in nodes
            if node.get("node_type") == "person"
        ]

        geometry_person_ids = {
            node["node_id"]
            for node in person_nodes
        }

        all_geometry_ids = {
            node["node_id"]
            for node in nodes
        }

        claims = get_claims(
            data["structured_evidence_text"]
        )

        expected = data["semantic_claim_count"]

        if len(claims) != expected:
            raise ValueError(
                f"{sample_id}: "
                f"{len(claims)} claims, expected {expected}"
            )

        # Collect node references from semantic claims.
        semantic_refs = defaultdict(list)

        for claim in claims:
            temporal = claim.get("temporal_evidence")

            if not isinstance(temporal, dict):
                continue

            node_id = temporal.get("node_id")

            if isinstance(node_id, str) and node_id:
                semantic_refs[node_id].append(claim)

        semantic_ids = set(semantic_refs)

        # Exact string matches only.
        matched_person = (
            semantic_ids & geometry_person_ids
        )

        matched_other = (
            semantic_ids & all_geometry_ids
        ) - geometry_person_ids

        unmatched = (
            semantic_ids - all_geometry_ids
        )

        unmatched_claims = sum(
            len(semantic_refs[node_id])
            for node_id in unmatched
        )

        if not semantic_ids:
            category = "no_semantic_node_reference"

        elif not unmatched:
            category = "all_references_present"

        elif len(geometry_person_ids) == 0:
            category = "no_geometry_person"

        elif len(geometry_person_ids) == 1:
            category = "single_person_unmatched"

        else:
            category = "multiple_people_unmatched"

        row = {
            "sample_id": sample_id,
            "dataset": dataset,
            "category": category,
            "geometry_person_count": len(
                geometry_person_ids
            ),
            "semantic_reference_count": len(
                semantic_ids
            ),
            "matched_person_ids": len(
                matched_person
            ),
            "matched_other_node_ids": len(
                matched_other
            ),
            "unmatched_reference_ids": len(
                unmatched
            ),
            "semantic_claim_count": len(claims),
            "claims_with_unmatched_reference": (
                unmatched_claims
            ),
            "geometry_ids": "|".join(
                sorted(geometry_person_ids)
            ),
            "semantic_ids": "|".join(
                sorted(semantic_ids)
            ),
            "unmatched_ids": "|".join(
                sorted(unmatched)
            ),
        }

        records.append(row)

        for name in ("ALL", dataset):
            s = summary[name]

            s["samples"] += 1
            s["claims"] += len(claims)

            s["semantic_reference_ids"] += len(
                semantic_ids
            )

            s["matched_person_ids"] += len(
                matched_person
            )

            s["matched_other_node_ids"] += len(
                matched_other
            )

            s["unmatched_reference_ids"] += len(
                unmatched
            )

            s["claims_with_unmatched_reference"] += (
                unmatched_claims
            )

            s["samples_with_unmatched_reference"] += (
                bool(unmatched)
            )

            s[category] += 1

        # Collect examples for later human inspection.
        review_groups[(dataset, category)].append({
            "sample_id": sample_id,
            "dataset": dataset,
            "category": category,
            "source_graph": str(path),
            "semantic_annotation_job_id": data.get(
                "semantic_annotation_job_id"
            ),
            "geometry_people": [
                {
                    "node_id": node["node_id"],
                    "category": node.get("category"),
                    "temporal_info": node.get(
                        "temporal_info", {}
                    ),
                }
                for node in person_nodes
            ],
            "semantic_references": [
                {
                    "node_id": node_id,
                    "claim_count": len(
                        semantic_refs[node_id]
                    ),
                    "descriptions": [
                        {
                            "type": claim.get("claim_type"),
                            "description": (
                                claim.get(
                                    "temporal_evidence", {}
                                ).get("free_description")
                            ),
                        }
                        for claim in semantic_refs[node_id][:3]
                    ],
                }
                for node_id in sorted(semantic_ids)
            ],
            "unmatched_ids": sorted(unmatched),
            "relations": graph.get(
                "relations", []
            )[:10],
        })

    # Save all sample-level statistics.
    csv_path = OUTPUT / "identity_link_cases.csv"

    with csv_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

    # Select cases from each dataset and category.
    rng = random.Random(42)
    review_cases = []

    for key in sorted(review_groups):
        candidates = review_groups[key]
        review_cases.extend(
            rng.sample(
                candidates,
                min(5, len(candidates))
            )
        )

    review_path = (
        OUTPUT / "manual_review_queue.jsonl"
    )

    with review_path.open(
        "w", encoding="utf-8"
    ) as f:
        for item in review_cases:
            f.write(
                json.dumps(
                    item, ensure_ascii=False
                ) + "\n"
            )

    # Build summary.
    result = {}

    for name, stats in summary.items():
        result[name] = dict(stats)

        result[name][
            "unmatched_sample_percent"
        ] = round(
            100 * stats[
                "samples_with_unmatched_reference"
            ] / stats["samples"],
            2
        )

    summary_path = (
        OUTPUT / "identity_link_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            result, ensure_ascii=False, indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print("=" * 60)
    print("S31AS IDENTITY LINK AUDIT COMPLETE")
    print("=" * 60)
    print(json.dumps(
        result, ensure_ascii=False, indent=2
    ))
    print("Manual review cases:", len(review_cases))
    print("Output:", OUTPUT)
    print(
        "Note: ID matching is not verified identity accuracy."
    )


if __name__ == "__main__":
    main()
