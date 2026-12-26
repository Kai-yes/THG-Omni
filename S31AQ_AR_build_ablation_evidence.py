#!/usr/bin/env python3

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "outputs/intentbench"
    / "s31r_predicted_graph_v1"
)

GEOMETRY_ROOT = (
    ROOT / "outputs/intentbench"
    / "s31aq_geometry_only_graph_v1"
)

SEMANTIC_ROOT = (
    ROOT / "outputs/intentbench"
    / "s31ar_semantic_only_graph_v1"
)

MARKER = "Predicted human-centric graph evidence:"


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )


def split_evidence(text, claim_count):
    geometry, marker, semantic = text.partition(MARKER)

    if not geometry.strip():
        raise ValueError("Missing geometric evidence")

    if not marker and claim_count > 0:
        raise ValueError("Missing semantic evidence marker")

    geometry_text = geometry.strip()

    # Keep all original semantic lines.
    # Do not regenerate, summarize or filter claims.
    semantic_text = (
        MARKER + "\n" + semantic.strip()
        if marker else MARKER
    )

    return geometry_text, semantic_text


def main():
    source_files = sorted(
        (SOURCE / "graphs").glob("*.json")
    )

    if not source_files:
        raise RuntimeError("No source graphs found")

    for root in (GEOMETRY_ROOT, SEMANTIC_ROOT):
        (root / "graphs").mkdir(parents=True, exist_ok=True)

    stats = Counter()

    for path in source_files:
        original = json.loads(
            path.read_text(encoding="utf-8")
        )

        text = original["structured_evidence_text"]
        claim_count = original["semantic_claim_count"]

        geometry_text, semantic_text = split_evidence(
            text, claim_count
        )

        # Independent output objects.
        geometry_obj = original.copy()
        semantic_obj = original.copy()

        geometry_obj["structured_evidence_text"] = geometry_text
        semantic_obj["structured_evidence_text"] = semantic_text

        save_json(
            GEOMETRY_ROOT / "graphs" / path.name,
            geometry_obj
        )

        save_json(
            SEMANTIC_ROOT / "graphs" / path.name,
            semantic_obj
        )

        stats["records"] += 1
        stats["semantic_claims_in_source"] += claim_count
        stats["original_characters"] += len(text)
        stats["geometry_only_characters"] += len(geometry_text)
        stats["semantic_only_characters"] += len(semantic_text)
        stats[f"task_{original['dataset']}"] += 1

    # Reuse the source graph-construction audit.
    # This does not imply that the new ablations
    # have undergone a separate graph audit.
    source_audit = SOURCE / "s19_exclusion_aware_audit.json"

    if not source_audit.is_file():
        raise FileNotFoundError(source_audit)

    for root in (GEOMETRY_ROOT, SEMANTIC_ROOT):
        audit_link = root / source_audit.name

        if not audit_link.exists():
            audit_link.symlink_to(source_audit.resolve())

        save_json(
            root / "ablation_report.json",
            {
                "source": str(SOURCE),
                "condition": (
                    "geometry_only"
                    if root == GEOMETRY_ROOT
                    else "semantic_only"
                ),
                "source_audit": str(source_audit),
                "source_audit_reused": True,
                "new_graph_audit_performed": False,
                "model_input_field": "structured_evidence_text",
                "stats": dict(stats),
            }
        )

    print("=" * 60)
    print("S31AQ / S31AR DATA PREPARATION COMPLETE")
    print("=" * 60)
    print(json.dumps(dict(stats), indent=2))
    print("Geometry:", GEOMETRY_ROOT)
    print("Semantic:", SEMANTIC_ROOT)


if __name__ == "__main__":
    main()
