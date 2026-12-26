#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Social-IQ S06
=============

Build question-conditioned structured multimodal evidence from frozen:

S02-v1.3 : question semantics / referents
S03-v2   : conservative referent-node candidate alignment
S04      : frozen CLIP soft descriptor grounding
S05      : question-independent temporal person-pair geometry

No model inference is performed.

Scientific-integrity constraints
--------------------------------
S06 does NOT use:
- answer
- final_answer
- solution
- options
- baseline predictions
- correctness
- downstream QA results

Important:
- S04 top-1 is NOT converted into hard identity.
- Historical node IDs such as man_1/woman_1 are neutralized before evidence
  serialization.
- High-level relations such as talks_to, likes, intends, feels are NOT inferred.
- Only measurable temporal/spatial geometry is serialized as visual evidence.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import json
import math
from pathlib import Path
from collections import Counter
from itertools import combinations


# =============================================================================
# PATHS
# =============================================================================

ROOT = _thg.ROOT

S03_PATH = (
    ROOT
    / "outputs/social_iq/s03_v2_node_alignment/"
      "social_iq_s03_v2_referent_node_alignment.jsonl"
)

S04_PATH = (
    ROOT
    / "outputs/social_iq/s04_visual_descriptor_grounding/"
      "social_iq_s04_clip_descriptor_grounding.jsonl"
)

S05_PATH = (
    ROOT
    / "outputs/social_iq/s05_temporal_interaction_geometry/"
      "social_iq_s05_temporal_interaction_geometry.jsonl"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/social_iq/s06_structured_evidence"
)

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "social_iq_s06_structured_evidence.jsonl"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "social_iq_s06_summary.json"
)

ERROR_JSONL = (
    OUTPUT_DIR
    / "social_iq_s06_errors.jsonl"
)

EXPECTED_SAMPLES = 2737

SCHEMA_VERSION = "social_iq_s06_structured_evidence_v1"


# =============================================================================
# IO
# =============================================================================

def load_jsonl(path):
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))

            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL {path}, line {line_no}: {exc}"
                )

    return rows


def save_json(path, obj):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = Path(str(path) + ".tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            obj,
            f,
            ensure_ascii=False,
            indent=2,
        )

    tmp.replace(path)


def save_jsonl(path, rows):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = Path(str(path) + ".tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    tmp.replace(path)


def index_by_sample_id(rows, name):
    result = {}

    for row in rows:
        sid = row.get("sample_id")

        if not sid:
            raise RuntimeError(
                f"{name}: row without sample_id"
            )

        if sid in result:
            raise RuntimeError(
                f"{name}: duplicate sample_id {sid}"
            )

        result[sid] = row

    return result


# =============================================================================
# NUMERIC UTILS
# =============================================================================

def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def weighted_mean(items):
    """
    items = [(value, weight), ...]
    """

    valid = [
        (float(v), float(w))
        for v, w in items
        if finite_number(v)
        and finite_number(w)
        and float(w) > 0
    ]

    if not valid:
        return None

    denom = sum(w for _, w in valid)

    if denom <= 0:
        return None

    return (
        sum(v * w for v, w in valid)
        /
        denom
    )


def rounded(value, n=6):
    if value is None:
        return None

    return round(
        float(value),
        n,
    )


# =============================================================================
# NEUTRAL NODE ALIASES
# =============================================================================

def build_neutral_aliases(s03_row):

    nodes = (
        s03_row
        .get("visual_person_nodes", {})
        .get("person_nodes", [])
    )

    alias_map = {}

    neutral_nodes = []

    for idx, node in enumerate(nodes, 1):

        old_id = node.get("node_id")

        if not old_id:
            continue

        alias = f"visual_person_{idx}"

        alias_map[old_id] = alias

        neutral_nodes.append({
            "visual_node_id":
                alias,

            #
            # Original category / semantic label intentionally omitted.
            #
            "num_observations":
                node.get("num_observations"),

            "first_frame":
                node.get("first_frame"),

            "last_frame":
                node.get("last_frame"),

            "coverage_ratio":
                node.get("coverage_ratio"),

            "quality_score":
                node.get("quality_score"),
        })

    return alias_map, neutral_nodes


# =============================================================================
# S04 INDEX
# =============================================================================

def build_s04_grounding_index(s04_row):

    result = {}

    for grounding in s04_row.get(
        "descriptor_groundings",
        [],
    ):

        rid = grounding.get(
            "referent_id"
        )

        if rid:
            result[rid] = grounding

    return result


# =============================================================================
# REFERENT DISTRIBUTIONS
# =============================================================================

def normalize_distribution(weights):

    clean = {}

    for node_id, weight in weights.items():

        if (
            node_id
            and finite_number(weight)
            and float(weight) > 0
        ):
            clean[node_id] = float(weight)

    total = sum(
        clean.values()
    )

    if total <= 0:
        return {}

    return {
        node_id: weight / total
        for node_id, weight
        in clean.items()
    }


def referent_distribution(
    alignment,
    s04_index,
):

    status = alignment.get(
        "alignment_status",
        ""
    )

    rid = alignment.get(
        "referent_id"
    )

    # -------------------------------------------------------------------------
    # Unique alignment
    # -------------------------------------------------------------------------

    if status == "unique_by_cardinality":

        ids = alignment.get(
            "aligned_node_ids",
            [],
        )

        if len(ids) == 1:
            return (
                {ids[0]: 1.0},
                "structural_unique",
            )

    # -------------------------------------------------------------------------
    # Explicit group
    # -------------------------------------------------------------------------

    if status == "group_all_person_nodes":

        ids = alignment.get(
            "aligned_node_ids",
            [],
        )

        if ids:
            weight = 1.0 / len(ids)

            return (
                {
                    node_id: weight
                    for node_id in ids
                },
                "explicit_group_uniform",
            )

    # -------------------------------------------------------------------------
    # Descriptor grounding from frozen S04
    # -------------------------------------------------------------------------

    if (
        status
        ==
        "unresolved_requires_attribute_grounding"
    ):

        grounding = s04_index.get(
            rid
        )

        if grounding:

            ranking = grounding.get(
                "ranking",
                [],
            )

            weights = {}

            for item in ranking:

                node_id = item.get(
                    "node_id"
                )

                weight = item.get(
                    "soft_weight"
                )

                if (
                    node_id
                    and finite_number(weight)
                ):
                    weights[node_id] = float(
                        weight
                    )

            weights = normalize_distribution(
                weights
            )

            if weights:
                return (
                    weights,
                    "clip_soft_descriptor_grounding",
                )

    # -------------------------------------------------------------------------
    # Generic ambiguity:
    # no evidence to prefer one candidate, so use uniform uncertainty.
    # -------------------------------------------------------------------------

    if status in {
        "unresolved_multiple_person_nodes",
        "insufficient_person_nodes",
    }:

        ids = alignment.get(
            "candidate_node_ids",
            [],
        )

        if ids:

            weight = 1.0 / len(ids)

            return (
                {
                    node_id: weight
                    for node_id in ids
                },
                "candidate_uniform_uncertainty",
            )

    return (
        {},
        "unresolved_no_visual_distribution",
    )


# =============================================================================
# S05 PAIR LOOKUP
# =============================================================================

def canonical_pair_key(a, b):
    return tuple(
        sorted(
            [a, b]
        )
    )


def build_pair_lookup(s05_row):

    lookup = {}

    for pair in s05_row.get(
        "person_pair_geometry",
        [],
    ):

        a = pair.get(
            "node_a"
        )

        b = pair.get(
            "node_b"
        )

        if not a or not b:
            continue

        lookup[
            canonical_pair_key(a, b)
        ] = pair

    return lookup


# =============================================================================
# ORIENTATION HANDLING
# =============================================================================

def oriented_position_summary(
    pair,
    first_node,
    second_node,
):

    a = pair.get(
        "node_a"
    )

    b = pair.get(
        "node_b"
    )

    p = pair.get(
        "relative_position_summary",
        {},
    )

    if (
        first_node == a
        and second_node == b
    ):

        return {
            "first_left_of_second":
                p.get("a_left_of_b_fraction"),

            "first_right_of_second":
                p.get("a_right_of_b_fraction"),

            "first_above_second":
                p.get("a_above_b_fraction"),

            "first_below_second":
                p.get("a_below_b_fraction"),
        }

    if (
        first_node == b
        and second_node == a
    ):

        return {
            "first_left_of_second":
                p.get("a_right_of_b_fraction"),

            "first_right_of_second":
                p.get("a_left_of_b_fraction"),

            "first_above_second":
                p.get("a_below_b_fraction"),

            "first_below_second":
                p.get("a_above_b_fraction"),
        }

    return {
        "first_left_of_second": None,
        "first_right_of_second": None,
        "first_above_second": None,
        "first_below_second": None,
    }


# =============================================================================
# REFERENT PAIR AGGREGATION
# =============================================================================

def aggregate_referent_pair(
    ref_a,
    ref_b,
    dist_a,
    dist_b,
    pair_lookup,
    alias_map,
):

    raw_joint = []

    same_node_mass = 0.0
    distinct_pair_mass = 0.0

    for node_a, wa in dist_a.items():

        for node_b, wb in dist_b.items():

            joint_weight = (
                float(wa)
                *
                float(wb)
            )

            if node_a == node_b:

                same_node_mass += (
                    joint_weight
                )

                continue

            distinct_pair_mass += (
                joint_weight
            )

            pair = pair_lookup.get(
                canonical_pair_key(
                    node_a,
                    node_b,
                )
            )

            if pair is None:
                continue

            raw_joint.append(
                (
                    node_a,
                    node_b,
                    joint_weight,
                    pair,
                )
            )

    usable_geometry_mass = sum(
        x[2]
        for x in raw_joint
    )

    if usable_geometry_mass <= 0:

        return {
            "referent_a":
                ref_a.get("referent_id"),

            "referent_b":
                ref_b.get("referent_id"),

            "description_a":
                ref_a.get(
                    "canonical_description"
                ),

            "description_b":
                ref_b.get(
                    "canonical_description"
                ),

            "same_node_probability_mass":
                rounded(
                    same_node_mass
                ),

            "distinct_node_probability_mass":
                rounded(
                    distinct_pair_mass
                ),

            "usable_geometry_probability_mass":
                rounded(
                    usable_geometry_mass
                ),

            "status":
                "no_pair_geometry_support",

            "aggregated_geometry":
                None,

            "pair_components":
                [],
        }

    components = []

    co_visible = []
    median_distance = []
    mean_distance = []
    min_distance = []
    distance_change = []

    mean_iou = []
    max_iou = []
    positive_iou_fraction = []

    left = []
    right = []
    above = []
    below = []

    co_visible_frames_weighted = []

    for (
        node_a,
        node_b,
        raw_weight,
        pair,
    ) in raw_joint:

        w = (
            raw_weight
            /
            usable_geometry_mass
        )

        temporal = pair.get(
            "temporal_support",
            {},
        )

        distance = pair.get(
            "distance_summary",
            {},
        )

        overlap = pair.get(
            "overlap_summary",
            {},
        )

        pos = oriented_position_summary(
            pair,
            node_a,
            node_b,
        )

        co_visible.append(
            (
                temporal.get(
                    "co_visible_ratio"
                ),
                w,
            )
        )

        co_visible_frames_weighted.append(
            (
                temporal.get(
                    "num_co_visible_frames"
                ),
                w,
            )
        )

        median_distance.append(
            (
                distance.get(
                    "median_normalized_center_distance"
                ),
                w,
            )
        )

        mean_distance.append(
            (
                distance.get(
                    "mean_normalized_center_distance"
                ),
                w,
            )
        )

        min_distance.append(
            (
                distance.get(
                    "min_normalized_center_distance"
                ),
                w,
            )
        )

        distance_change.append(
            (
                distance.get(
                    "late_minus_early_distance"
                ),
                w,
            )
        )

        mean_iou.append(
            (
                overlap.get(
                    "mean_bbox_iou"
                ),
                w,
            )
        )

        max_iou.append(
            (
                overlap.get(
                    "max_bbox_iou"
                ),
                w,
            )
        )

        positive_iou_fraction.append(
            (
                overlap.get(
                    "positive_iou_frame_fraction"
                ),
                w,
            )
        )

        left.append(
            (
                pos.get(
                    "first_left_of_second"
                ),
                w,
            )
        )

        right.append(
            (
                pos.get(
                    "first_right_of_second"
                ),
                w,
            )
        )

        above.append(
            (
                pos.get(
                    "first_above_second"
                ),
                w,
            )
        )

        below.append(
            (
                pos.get(
                    "first_below_second"
                ),
                w,
            )
        )

        components.append({
            "visual_node_a":
                alias_map.get(
                    node_a,
                    "unknown_visual_person",
                ),

            "visual_node_b":
                alias_map.get(
                    node_b,
                    "unknown_visual_person",
                ),

            "normalized_joint_weight":
                rounded(w),

            "num_co_visible_frames":
                temporal.get(
                    "num_co_visible_frames"
                ),

            "co_visible_ratio":
                temporal.get(
                    "co_visible_ratio"
                ),
        })

    aggregated = {

        "expected_co_visible_ratio":
            rounded(
                weighted_mean(
                    co_visible
                )
            ),

        "expected_num_co_visible_frames":
            rounded(
                weighted_mean(
                    co_visible_frames_weighted
                )
            ),

        "expected_mean_normalized_distance":
            rounded(
                weighted_mean(
                    mean_distance
                )
            ),

        "expected_median_normalized_distance":
            rounded(
                weighted_mean(
                    median_distance
                )
            ),

        "expected_min_normalized_distance":
            rounded(
                weighted_mean(
                    min_distance
                )
            ),

        "expected_late_minus_early_distance":
            rounded(
                weighted_mean(
                    distance_change
                )
            ),

        "expected_mean_bbox_iou":
            rounded(
                weighted_mean(
                    mean_iou
                )
            ),

        "expected_max_bbox_iou":
            rounded(
                weighted_mean(
                    max_iou
                )
            ),

        "expected_positive_iou_frame_fraction":
            rounded(
                weighted_mean(
                    positive_iou_fraction
                )
            ),

        "probability_first_left_of_second":
            rounded(
                weighted_mean(
                    left
                )
            ),

        "probability_first_right_of_second":
            rounded(
                weighted_mean(
                    right
                )
            ),

        "probability_first_above_second":
            rounded(
                weighted_mean(
                    above
                )
            ),

        "probability_first_below_second":
            rounded(
                weighted_mean(
                    below
                )
            ),
    }

    return {

        "referent_a":
            ref_a.get(
                "referent_id"
            ),

        "referent_b":
            ref_b.get(
                "referent_id"
            ),

        "description_a":
            ref_a.get(
                "canonical_description"
            ),

        "description_b":
            ref_b.get(
                "canonical_description"
            ),

        #
        # Important uncertainty diagnostic:
        #
        # If both referents assign probability to the same visual node,
        # that mass is recorded rather than silently ignored.
        #
        "same_node_probability_mass":
            rounded(
                same_node_mass
            ),

        "distinct_node_probability_mass":
            rounded(
                distinct_pair_mass
            ),

        "usable_geometry_probability_mass":
            rounded(
                usable_geometry_mass
            ),

        "status":
            "ok",

        "aggregated_geometry":
            aggregated,

        "pair_components":
            components,
    }


# =============================================================================
# EVIDENCE TEXT
# =============================================================================

def fmt(value, digits=3):

    if value is None:
        return "unknown"

    return f"{float(value):.{digits}f}"


def build_evidence_text(
    s03_row,
    referent_records,
    referent_pairs,
):

    lines = []

    lines.append(
        "Structured visual evidence "
        "(uncertain grounding is preserved):"
    )

    # -------------------------------------------------------------------------
    # Query semantics
    # -------------------------------------------------------------------------

    semantics = s03_row.get(
        "requested_semantics",
        [],
    )

    if semantics:

        lines.append(
            "- Question-side requested semantics: "
            + ", ".join(
                str(x)
                for x in semantics
            )
            + "."
        )

    # -------------------------------------------------------------------------
    # Referent grounding
    # -------------------------------------------------------------------------

    if referent_records:

        lines.append(
            "- Referent grounding:"
        )

        for ref in referent_records:

            description = (
                ref.get(
                    "canonical_description"
                )
                or ref.get(
                    "referent_id"
                )
            )

            dist = ref.get(
                "visual_node_distribution",
                []
            )

            if not dist:

                lines.append(
                    f"  * {description}: "
                    f"visual identity unresolved."
                )

                continue

            rendered = ", ".join(
                f"{x['visual_node_id']} "
                f"(weight={x['weight']:.3f})"
                for x in dist
            )

            lines.append(
                f"  * {description}: "
                f"{rendered}; "
                f"basis={ref['grounding_basis']}."
            )

    # -------------------------------------------------------------------------
    # Pair geometry
    # -------------------------------------------------------------------------

    valid_pairs = [
        p
        for p in referent_pairs
        if p.get("status") == "ok"
    ]

    if valid_pairs:

        lines.append(
            "- Referent-pair temporal geometry:"
        )

        for pair in valid_pairs:

            a = pair.get(
                "description_a"
            )

            b = pair.get(
                "description_b"
            )

            g = pair.get(
                "aggregated_geometry",
                {},
            )

            lines.append(
                "  * "
                f"{a} <-> {b}: "
                f"co-visible={fmt(g.get('expected_co_visible_ratio'))}, "
                f"median normalized distance="
                f"{fmt(g.get('expected_median_normalized_distance'))}, "
                f"late-minus-early distance="
                f"{fmt(g.get('expected_late_minus_early_distance'))}, "
                f"bbox IoU="
                f"{fmt(g.get('expected_mean_bbox_iou'))}, "
                f"P(first left of second)="
                f"{fmt(g.get('probability_first_left_of_second'))}, "
                f"P(first above second)="
                f"{fmt(g.get('probability_first_above_second'))}, "
                f"same-node ambiguity mass="
                f"{fmt(pair.get('same_node_probability_mass'))}."
            )

    if not valid_pairs:

        lines.append(
            "- No reliable referent-pair temporal geometry "
            "was available."
        )

    lines.append(
        "- Caution: geometric proximity/co-visibility does not "
        "by itself prove conversation, intention, emotion, or "
        "social relationship."
    )

    return "\n".join(
        lines
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 100)
    print(
        "Social-IQ S06 - Question-Conditioned Structured Evidence"
    )
    print("=" * 100)

    print()
    print("Scientific-integrity policy:")
    print("  S03 referent candidates used      : YES")
    print("  S04 soft CLIP grounding used      : YES")
    print("  S04 hard Top-1 identity used      : NO")
    print("  S05 temporal geometry used        : YES")
    print("  answer/options/solution used      : NO")
    print("  predictions/correctness used      : NO")
    print("  high-level social facts invented  : NO")
    print("  historical node semantic prefix   : HIDDEN")
    print()

    # -------------------------------------------------------------------------
    # Load
    # -------------------------------------------------------------------------

    s03_rows = load_jsonl(
        S03_PATH
    )

    s04_rows = load_jsonl(
        S04_PATH
    )

    s05_rows = load_jsonl(
        S05_PATH
    )

    for name, rows in [
        ("S03", s03_rows),
        ("S04", s04_rows),
        ("S05", s05_rows),
    ]:

        if len(rows) != EXPECTED_SAMPLES:

            raise RuntimeError(
                f"{name}: expected "
                f"{EXPECTED_SAMPLES}, "
                f"found {len(rows)}"
            )

    s04_index = index_by_sample_id(
        s04_rows,
        "S04",
    )

    s05_index = index_by_sample_id(
        s05_rows,
        "S05",
    )

    outputs = []
    errors = []

    evidence_status_counter = Counter()
    grounding_basis_counter = Counter()

    total_referents = 0
    referents_with_distribution = 0

    total_referent_pairs = 0
    referent_pairs_with_geometry = 0
    referent_pairs_without_geometry = 0

    samples_with_pair_geometry = 0

    # -------------------------------------------------------------------------
    # Process
    # -------------------------------------------------------------------------

    for idx, s03 in enumerate(
        s03_rows,
        start=1,
    ):

        try:

            sid = s03[
                "sample_id"
            ]

            question = s03.get(
                "question",
                "",
            )

            s04 = s04_index[
                sid
            ]

            s05 = s05_index[
                sid
            ]

            alias_map, neutral_nodes = (
                build_neutral_aliases(
                    s03
                )
            )

            clip_groundings = (
                build_s04_grounding_index(
                    s04
                )
            )

            pair_lookup = build_pair_lookup(
                s05
            )

            alignments = s03.get(
                "referent_node_alignments",
                [],
            )

            referent_records = []

            distributions_by_ref = {}

            alignments_by_ref = {}

            # -------------------------------------------------------------
            # Referent distributions
            # -------------------------------------------------------------

            for alignment in alignments:

                rid = alignment.get(
                    "referent_id"
                )

                if not rid:
                    continue

                total_referents += 1

                distribution, basis = (
                    referent_distribution(
                        alignment,
                        clip_groundings,
                    )
                )

                grounding_basis_counter[
                    basis
                ] += 1

                if distribution:
                    referents_with_distribution += 1

                distributions_by_ref[
                    rid
                ] = distribution

                alignments_by_ref[
                    rid
                ] = alignment

                neutral_distribution = []

                for old_node_id, weight in (
                    sorted(
                        distribution.items(),
                        key=lambda x: x[1],
                        reverse=True,
                    )
                ):

                    alias = alias_map.get(
                        old_node_id
                    )

                    if alias is None:
                        continue

                    neutral_distribution.append({
                        "visual_node_id":
                            alias,

                        "weight":
                            rounded(weight),
                    })

                referent_records.append({

                    "referent_id":
                        rid,

                    "canonical_description":
                        alignment.get(
                            "canonical_description"
                        ),

                    "entity_type":
                        alignment.get(
                            "entity_type"
                        ),

                    "number":
                        alignment.get(
                            "number"
                        ),

                    "grounding_basis":
                        basis,

                    "visual_node_distribution":
                        neutral_distribution,

                    "hard_identity_assignment":
                        None,
                })

            # -------------------------------------------------------------
            # Referential pairs
            # -------------------------------------------------------------

            referent_pairs = []

            pairable_alignments = [
                x
                for x in alignments
                if x.get("referent_id")
            ]

            for ref_a, ref_b in combinations(
                pairable_alignments,
                2,
            ):

                rid_a = ref_a[
                    "referent_id"
                ]

                rid_b = ref_b[
                    "referent_id"
                ]

                dist_a = distributions_by_ref.get(
                    rid_a,
                    {},
                )

                dist_b = distributions_by_ref.get(
                    rid_b,
                    {},
                )

                total_referent_pairs += 1

                if not dist_a or not dist_b:

                    result = {

                        "referent_a":
                            rid_a,

                        "referent_b":
                            rid_b,

                        "description_a":
                            ref_a.get(
                                "canonical_description"
                            ),

                        "description_b":
                            ref_b.get(
                                "canonical_description"
                            ),

                        "same_node_probability_mass":
                            None,

                        "distinct_node_probability_mass":
                            None,

                        "usable_geometry_probability_mass":
                            None,

                        "status":
                            "missing_grounding_distribution",

                        "aggregated_geometry":
                            None,

                        "pair_components":
                            [],
                    }

                else:

                    result = aggregate_referent_pair(
                        ref_a=ref_a,
                        ref_b=ref_b,
                        dist_a=dist_a,
                        dist_b=dist_b,
                        pair_lookup=pair_lookup,
                        alias_map=alias_map,
                    )

                referent_pairs.append(
                    result
                )

                if result.get(
                    "status"
                ) == "ok":

                    referent_pairs_with_geometry += 1

                else:

                    referent_pairs_without_geometry += 1

            sample_has_geometry = any(
                p.get("status") == "ok"
                for p in referent_pairs
            )

            if sample_has_geometry:
                samples_with_pair_geometry += 1

            # -------------------------------------------------------------
            # Evidence status
            # -------------------------------------------------------------

            if sample_has_geometry:

                evidence_status = (
                    "referent_and_temporal_geometry"
                )

            elif any(
                r.get(
                    "visual_node_distribution"
                )
                for r in referent_records
            ):

                evidence_status = (
                    "referent_grounding_only"
                )

            else:

                evidence_status = (
                    "limited_visual_structure"
                )

            evidence_status_counter[
                evidence_status
            ] += 1

            evidence_text = build_evidence_text(
                s03_row=s03,
                referent_records=referent_records,
                referent_pairs=referent_pairs,
            )

            outputs.append({

                "schema_version":
                    SCHEMA_VERSION,

                "sample_id":
                    sid,

                "dataset":
                    "social_iq",

                "question":
                    question,

                "question_parse_status":
                    s03.get(
                        "question_parse_status"
                    ),

                "requested_semantics":
                    s03.get(
                        "requested_semantics",
                        [],
                    ),

                "query_structure":
                    s03.get(
                        "query_structure",
                        {},
                    ),

                "visual_nodes":
                    neutral_nodes,

                "referent_grounding":
                    referent_records,

                "referent_pair_geometry":
                    referent_pairs,

                "evidence_status":
                    evidence_status,

                "structured_evidence_text":
                    evidence_text,

                "scientific_integrity": {

                    "answer_used":
                        False,

                    "options_used":
                        False,

                    "solution_used":
                        False,

                    "prediction_used":
                        False,

                    "correctness_used":
                        False,

                    "clip_top1_used_as_hard_identity":
                        False,

                    "question_guided_node_category_exposed":
                        False,

                    "semantic_social_relation_invented":
                        False,
                },
            })

        except Exception as exc:

            errors.append({
                "sample_id":
                    s03.get(
                        "sample_id"
                    ),

                "error":
                    str(exc),
            })

        if idx % 300 == 0:

            print(
                f"[{idx}/{EXPECTED_SAMPLES}] "
                f"outputs={len(outputs)} "
                f"errors={len(errors)}"
            )

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    if (
        len(outputs)
        +
        len(errors)
        != EXPECTED_SAMPLES
    ):

        raise RuntimeError(
            "Processed sample count mismatch."
        )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    summary = {

        "schema_version":
            "social_iq_s06_summary_v1",

        "expected_samples":
            EXPECTED_SAMPLES,

        "successful_samples":
            len(outputs),

        "error_count":
            len(errors),

        "evidence_status_counts":
            dict(
                evidence_status_counter.most_common()
            ),

        "grounding_basis_counts":
            dict(
                grounding_basis_counter.most_common()
            ),

        "total_referents":
            total_referents,

        "referents_with_visual_distribution":
            referents_with_distribution,

        "total_referent_pairs":
            total_referent_pairs,

        "referent_pairs_with_geometry":
            referent_pairs_with_geometry,

        "referent_pairs_without_geometry":
            referent_pairs_without_geometry,

        "samples_with_referent_pair_geometry":
            samples_with_pair_geometry,

        "scientific_integrity": {

            "answer_used":
                False,

            "options_used":
                False,

            "solution_used":
                False,

            "prediction_used":
                False,

            "correctness_used":
                False,

            "hard_clip_identity_assignment":
                False,

            "historical_question_guided_node_labels_exposed":
                False,

            "high_level_social_relation_generated":
                False,

            "threshold_tuning":
                False,
        },

        "interpretation_note":
            (
                "S06 preserves visual grounding uncertainty and "
                "probabilistically aggregates measurable S05 geometry "
                "over possible distinct person-node assignments."
            ),
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_jsonl(
        OUTPUT_JSONL,
        outputs,
    )

    save_json(
        SUMMARY_JSON,
        summary,
    )

    save_jsonl(
        ERROR_JSONL,
        errors,
    )

    print()
    print("=" * 100)
    print("S06 RESULTS")
    print("=" * 100)
    print()

    print(
        "Successful samples:",
        len(outputs),
    )

    print(
        "Errors:",
        len(errors),
    )

    print()

    print(
        "Evidence status:",
        dict(
            evidence_status_counter.most_common()
        ),
    )

    print()

    print(
        "Grounding basis:",
        dict(
            grounding_basis_counter.most_common()
        ),
    )

    print()

    print(
        "Total referents:",
        total_referents,
    )

    print(
        "Referents with visual distribution:",
        referents_with_distribution,
    )

    print()

    print(
        "Total referent pairs:",
        total_referent_pairs,
    )

    print(
        "Referent pairs with geometry:",
        referent_pairs_with_geometry,
    )

    print(
        "Referent pairs without geometry:",
        referent_pairs_without_geometry,
    )

    print(
        "Samples with referent-pair geometry:",
        samples_with_pair_geometry,
    )

    print()

    print(
        "Output :",
        OUTPUT_JSONL,
    )

    print(
        "Summary:",
        SUMMARY_JSON,
    )

    print(
        "Errors :",
        ERROR_JSONL,
    )

    print()

    print(
        "[PASS] S06 completed with uncertainty-preserving "
        "structured visual evidence."
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
