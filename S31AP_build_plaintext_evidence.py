
#!/usr/bin/env python3
"""
S31AP: Convert structured graph evidence into plain-text evidence.

- Read existing S31R predicted graphs.
- Convert geometric and semantic evidence into natural language.
- Preserve all original JSON fields except structured_evidence_text.
- Do not use benchmark answers.
- Do not modify original graph files.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


PERSON = re.compile(
    r'^- (\S+) \(([^)]+)\): observed in (\d+) sampled frames; coverage=(.+)\.$'
)

REL = re.compile(
    r'^- \(([^,]+), ([^,]+), ([^)]+)\)$'
)

MARKER = "Predicted human-centric graph evidence:"


def say_value(value):
    if isinstance(value, dict):
        return "; ".join(
            f"{k.replace('_', ' ')}: {say_value(v)}"
            for k, v in value.items()
        )

    if isinstance(value, list):
        return ", ".join(map(say_value, value))

    if value is None:
        return "null"

    if isinstance(value, bool):
        return str(value).lower()

    return str(value)


def render_claim(claim, index):
    claim_type = claim["claim_type"].replace("_", " ")
    t = claim["temporal_evidence"]

    who = t.get("node_id")
    desc = t.get("free_description")
    start = t.get("start_ratio")
    end = t.get("end_ratio")
    evidence = t.get("evidence_ratios")
    confidence = t.get("confidence")

    parts = [f"Claim {index} is a {claim_type}."]

    if who is not None:
        parts.append(
            f"The declared participant identifier is {say_value(who)}."
        )

    if start is not None and end is not None:
        parts.append(
            f"The claim applies between normalized video times "
            f"{start} and {end}."
        )

    if desc is not None:
        parts.append(
            f"Observed description: {say_value(desc)}"
        )

    if evidence is not None:
        parts.append(
            f"Supporting evidence occurs at normalized video times "
            f"{say_value(evidence)}."
        )

    if confidence is not None:
        parts.append(
            f"Claim confidence is {say_value(confidence)}."
        )

    known = {
        "node_id",
        "free_description",
        "start_ratio",
        "end_ratio",
        "evidence_ratios",
        "confidence",
    }

    # Keep any additional temporal fields.
    for key, value in t.items():
        if key not in known:
            parts.append(
                f"{key.replace('_', ' ')}: {say_value(value)}."
            )

    # Keep additional claim fields.
    for key, value in claim.items():
        if key not in {"claim_type", "temporal_evidence"}:
            parts.append(
                f"{key.replace('_', ' ')}: {say_value(value)}."
            )

    return " ".join(parts)


def convert(text, expected_claims):
    # Separate geometric evidence and semantic evidence.
    if MARKER in text:
        before, after = text.split(MARKER, 1)

    elif expected_claims == 0:
        before, after = text, ""

    else:
        raise ValueError(
            "Missing semantic evidence separator"
        )

    # Convert geometric information.
    geometry = []

    for raw in before.splitlines():
        line = raw.strip()

        if not line:
            continue

        if line in {
            "SAM3 geometric graph evidence:",
            "Verified person-centric video scene graph:",
        }:
            continue

        person_match = PERSON.fullmatch(line)

        if person_match:
            pid, category, frames, coverage = person_match.groups()

            geometry.append(
                f"{pid} is recorded as {category}, "
                f"visible in {frames} sampled frames "
                f"with coverage ratio {coverage}."
            )
            continue

        relation_match = REL.fullmatch(line)

        if relation_match:
            subject, relation, obj = relation_match.groups()

            geometry.append(
                f"{subject} has relation "
                f"{relation.replace('_', ' ')} to {obj}."
            )
            continue

        # Preserve unexpected geometric text.
        geometry.append(
            f"Additional geometric evidence: {line}"
        )

    # Parse semantic claims.
    claims = []
    semantic_ids = set()
    other_lines = []

    for line_number, raw in enumerate(after.splitlines(), 1):
        line = raw.strip()

        if not line:
            continue

        # Ordinary text is not parsed as JSON.
        if not line.startswith("{"):
            other_lines.append(line)
            continue

        try:
            claim = json.loads(line)

        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid semantic JSON at line {line_number}: "
                f"{line[:160]}"
            ) from exc

        claims.append(claim)

        node = claim.get(
            "temporal_evidence", {}
        ).get("node_id")

        if isinstance(node, str):
            semantic_ids.add(node)

    # Build natural-language evidence.
    result = ["Person and spatial evidence:"]

    result.extend(geometry)

    result.append("Semantic observations:")

    for index, claim in enumerate(claims, 1):
        result.append(render_claim(claim, index))

    # Retain additional source text.
    for line in other_lines:
        result.append(
            f"Additional source evidence: {line}"
        )

    prose = "\n".join(result)

    return prose, claims, semantic_ids, other_lines


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="outputs/intentbench/"
                "s31r_predicted_graph_v1/graphs",
    )

    parser.add_argument(
        "--output",
        default="outputs/intentbench/"
                "s31ap_plain_text_graph_v1/graphs",
    )

    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.output)

    files = sorted(src.glob("*.json"))

    if not files:
        raise SystemExit(
            f"No input JSON files found: {src}"
        )

    dst.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    examples = []

    for fp in files:
        obj = json.loads(
            fp.read_text(encoding="utf-8")
        )

        try:
            prose, claims, semantic_ids, other_lines = convert(
                obj["structured_evidence_text"],
                obj["semantic_claim_count"],
            )

        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(
                f"{fp.name}: {exc}"
            ) from exc

        # Check semantic claim count.
        expected = obj["semantic_claim_count"]

        if len(claims) != expected:
            raise ValueError(
                f"{fp.name}: claim count mismatch: "
                f"{len(claims)} vs {expected}"
            )

        # Check geometric and semantic identifiers.
        geometry_ids = {
            node["node_id"]
            for node in obj["scene_graph"]["nodes"]
            if node.get("node_type") == "person"
        }

        unmatched_ids = semantic_ids - geometry_ids

        # Collect statistics.
        stats["records"] += 1
        stats["claims"] += len(claims)

        stats["original_characters"] += len(
            obj["structured_evidence_text"]
        )

        stats["plain_text_characters"] += len(prose)

        stats["non_json_semantic_lines"] += len(other_lines)

        stats["records_with_unmatched_semantic_ids"] += bool(
            unmatched_ids
        )

        stats["unmatched_semantic_id_occurrences"] += len(
            unmatched_ids
        )

        stats[f"task_{obj['dataset']}"] += 1

        # Replace text only.
        obj["structured_evidence_text"] = prose

        output_file = dst / fp.name

        output_file.write_text(
            json.dumps(
                obj,
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        if len(examples) < 3:
            examples.append({
                "file": fp.name,
                "task": obj["dataset"],
                "unmatched_ids": sorted(unmatched_ids),
                "preview": prose[:900],
            })

    report = {
        "input_dir": str(src),
        "output_dir": str(dst),
        "stats": dict(stats),
        "examples": examples,
    }

    report_file = dst.parent / "conversion_report.json"

    report_file.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
