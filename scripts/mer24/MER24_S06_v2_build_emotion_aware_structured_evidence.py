#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MER24 S06-v2
============

Build emotion-aware structured visual evidence from frozen:

S03  : conservative question referent -> person-node grounding
S04  : frozen CLIP soft descriptor grounding
S04E : question-independent temporal affective visual evidence
S05  : question-independent measurable person-pair geometry

Scientific-integrity constraints
--------------------------------
S06-v2 does NOT use:
- options
- answer
- final_answer
- solution
- clean_list
- predictions
- correctness
- downstream QA results

Important:
- S04 Top-1 is NOT converted to hard identity.
- S04E Top-1 emotion descriptor is NOT treated as a hard emotion label.
- Historical node IDs such as man_1/woman_1 are never serialized.
- Person-pair geometry is not interpreted as conversation, intention,
  emotion, or social relationship.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import json
import math
from pathlib import Path
from collections import Counter


# =============================================================================
# PATHS
# =============================================================================

ROOT = _thg.ROOT

S03_PATH = (
    ROOT
    / "outputs/mer24/s03_v2_node_alignment/"
      "mer24_s03_v2_referent_node_alignment.jsonl"
)

S04_PATH = (
    ROOT
    / "outputs/mer24/s04_visual_descriptor_grounding/"
      "mer24_s04_clip_descriptor_grounding.jsonl"
)

S04E_PATH = (
    ROOT
    / "outputs/mer24/s04e_temporal_emotion_evidence/"
      "mer24_s04e_temporal_emotion_evidence.jsonl"
)

S05_PATH = (
    ROOT
    / "outputs/mer24/s05_temporal_interaction_geometry/"
      "mer24_s05_temporal_interaction_geometry.jsonl"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/mer24/s06_v2_emotion_aware_structured_evidence"
)

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "mer24_s06_v2_emotion_aware_structured_evidence.jsonl"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "mer24_s06_v2_summary.json"
)

ERROR_JSONL = (
    OUTPUT_DIR
    / "mer24_s06_v2_errors.jsonl"
)

EXPECTED_SAMPLES = 150

SCHEMA_VERSION = (
    "mer24_s06_v2_emotion_aware_structured_evidence_v1"
)


# =============================================================================
# FROZEN SERIALIZATION PROTOCOL
# =============================================================================

# Text-compression only.
# Full 16-way distributions remain in S04E JSON.
TOP_K_AFFECTIVE_DESCRIPTORS = 4

TEMPORAL_VIEW_ORDER = (
    "early",
    "middle",
    "late",
    "global",
)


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
                rows.append(
                    json.loads(line)
                )

            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL {path}, "
                    f"line {line_no}: {exc}"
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
                f"{name}: missing sample_id"
            )

        if sid in result:
            raise RuntimeError(
                f"{name}: duplicate sample_id {sid}"
            )

        result[sid] = row

    return result


# =============================================================================
# UTILS
# =============================================================================

def finite_number(value):

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def rounded(value, n=6):

    if not finite_number(value):
        return None

    return round(
        float(value),
        n,
    )


def fmt(value, digits=3):

    if not finite_number(value):
        return "unknown"

    return f"{float(value):.{digits}f}"


def normalize_distribution(weights):

    clean = {}

    for node_id, weight in weights.items():

        if (
            node_id
            and finite_number(weight)
            and float(weight) > 0
        ):
            clean[node_id] = float(weight)

    total = sum(clean.values())

    if total <= 0:
        return {}

    return {
        node_id: weight / total
        for node_id, weight in clean.items()
    }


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

    for idx, node in enumerate(
        nodes,
        start=1,
    ):

        old_id = node.get("node_id")

        if not old_id:
            continue

        alias = f"visual_person_{idx}"

        alias_map[old_id] = alias

        neutral_nodes.append({
            "visual_node_id":
                alias,

            "num_observations":
                node.get(
                    "num_observations"
                ),

            "first_frame":
                node.get(
                    "first_frame"
                ),

            "last_frame":
                node.get(
                    "last_frame"
                ),

            "coverage_ratio":
                node.get(
                    "coverage_ratio"
                ),

            "quality_score":
                node.get(
                    "quality_score"
                ),
        })

    return alias_map, neutral_nodes


# =============================================================================
# S04 REFERENT GROUNDING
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


def referent_distribution(
    alignment,
    s04_index,
):

    status = alignment.get(
        "alignment_status",
        "",
    )

    rid = alignment.get(
        "referent_id"
    )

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

    if (
        status
        ==
        "unresolved_requires_attribute_grounding"
    ):

        grounding = s04_index.get(
            rid
        )

        if grounding:

            weights = {}

            for item in grounding.get(
                "ranking",
                [],
            ):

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
# S04E TEMPORAL AFFECTIVE EVIDENCE
# =============================================================================

def index_s04e_persons(s04e_row):

    result = {}

    for person in s04e_row.get(
        "person_emotion_evidence",
        [],
    ):

        vid = person.get(
            "visual_node_id"
        )

        if vid:
            result[vid] = person

    return result


def compact_affective_view(view):

    if not isinstance(view, dict):
        return {
            "status": "missing",
            "used_frames": [],
            "num_crops": 0,
            "top_descriptors": [],
        }

    status = view.get(
        "status",
        "missing",
    )

    ranking = view.get(
        "emotion_distribution",
        [],
    )

    top = []

    if status == "ok":

        for item in ranking[
            :TOP_K_AFFECTIVE_DESCRIPTORS
        ]:

            top.append({
                "descriptor":
                    item.get(
                        "descriptor"
                    ),

                "clip_cosine_similarity":
                    item.get(
                        "clip_cosine_similarity"
                    ),

                "soft_weight":
                    item.get(
                        "soft_weight"
                    ),

                "rank":
                    item.get(
                        "rank"
                    ),
            })

    return {
        "status":
            status,

        "used_frames":
            view.get(
                "used_frames",
                [],
            ),

        "num_crops":
            view.get(
                "num_crops",
                0,
            ),

        "top_descriptors":
            top,
    }


def build_compact_affective_nodes(
    neutral_nodes,
    s04e_row,
):

    person_index = index_s04e_persons(
        s04e_row
    )

    records = []

    for node in neutral_nodes:

        visual_node_id = node[
            "visual_node_id"
        ]

        source = person_index.get(
            visual_node_id
        )

        if source is None:

            records.append({
                "visual_node_id":
                    visual_node_id,

                "status":
                    "missing_s04e_person",

                "temporal_affective_evidence":
                    {},
            })

            continue

        temporal = source.get(
            "temporal_emotion_evidence",
            {},
        )

        views = {}

        for view_name in (
            TEMPORAL_VIEW_ORDER
        ):

            views[
                view_name
            ] = compact_affective_view(
                temporal.get(
                    view_name,
                    {},
                )
            )

        records.append({
            "visual_node_id":
                visual_node_id,

            "status":
                "ok",

            "temporal_affective_evidence":
                views,

            "hard_emotion_assignment":
                None,
        })

    return records


# =============================================================================
# S05 PERSON-PAIR GEOMETRY
# =============================================================================

def neutralize_pair_geometry(
    s05_row,
    alias_map,
):

    records = []

    for pair in s05_row.get(
        "person_pair_geometry",
        [],
    ):

        old_a = pair.get(
            "node_a"
        )

        old_b = pair.get(
            "node_b"
        )

        if (
            old_a not in alias_map
            or old_b not in alias_map
        ):
            continue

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

        position = pair.get(
            "relative_position_summary",
            {},
        )

        records.append({
            "visual_node_a":
                alias_map[old_a],

            "visual_node_b":
                alias_map[old_b],

            "num_co_visible_frames":
                temporal.get(
                    "num_co_visible_frames"
                ),

            "co_visible_ratio":
                temporal.get(
                    "co_visible_ratio"
                ),

            "mean_normalized_center_distance":
                distance.get(
                    "mean_normalized_center_distance"
                ),

            "median_normalized_center_distance":
                distance.get(
                    "median_normalized_center_distance"
                ),

            "min_normalized_center_distance":
                distance.get(
                    "min_normalized_center_distance"
                ),

            "late_minus_early_distance":
                distance.get(
                    "late_minus_early_distance"
                ),

            "mean_bbox_iou":
                overlap.get(
                    "mean_bbox_iou"
                ),

            "max_bbox_iou":
                overlap.get(
                    "max_bbox_iou"
                ),

            "positive_iou_frame_fraction":
                overlap.get(
                    "positive_iou_frame_fraction"
                ),

            "a_left_of_b_fraction":
                position.get(
                    "a_left_of_b_fraction"
                ),

            "a_right_of_b_fraction":
                position.get(
                    "a_right_of_b_fraction"
                ),

            "a_above_b_fraction":
                position.get(
                    "a_above_b_fraction"
                ),

            "a_below_b_fraction":
                position.get(
                    "a_below_b_fraction"
                ),

            "interpretation":
                "measurable_visual_geometry_only",
        })

    return records


# =============================================================================
# TEXT SERIALIZATION
# =============================================================================

def render_descriptor_list(
    top_descriptors,
):

    if not top_descriptors:
        return "unavailable"

    parts = []

    for item in top_descriptors:

        descriptor = item.get(
            "descriptor",
            "unknown",
        )

        score = item.get(
            "clip_cosine_similarity"
        )

        weight = item.get(
            "soft_weight"
        )

        parts.append(
            f"{descriptor}"
            f"(sim={fmt(score)}, "
            f"weight={fmt(weight)})"
        )

    return ", ".join(parts)


def build_evidence_text(
    s03_row,
    referent_records,
    affective_nodes,
    pair_geometry,
):

    lines = []

    lines.append(
        "Emotion-aware structured visual evidence "
        "(soft visual evidence; uncertainty preserved):"
    )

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
            "- Question referent grounding:"
        )

        for ref in referent_records:

            description = (
                ref.get(
                    "canonical_description"
                )
                or
                ref.get(
                    "referent_id"
                )
            )

            distribution = ref.get(
                "visual_node_distribution",
                [],
            )

            if not distribution:

                lines.append(
                    f"  * {description}: "
                    "visual identity unresolved."
                )

                continue

            rendered = ", ".join(
                f"{item['visual_node_id']} "
                f"(weight={item['weight']:.3f})"
                for item in distribution
            )

            lines.append(
                f"  * {description}: "
                f"{rendered}; "
                f"basis={ref['grounding_basis']}."
            )

    else:

        lines.append(
            "- No explicit question-side person referent "
            "was available for grounding."
        )

    # -------------------------------------------------------------------------
    # Temporal affective evidence
    # -------------------------------------------------------------------------

    if affective_nodes:

        lines.append(
            "- Temporal person-level affective visual evidence:"
        )

        for person in affective_nodes:

            vid = person.get(
                "visual_node_id"
            )

            lines.append(
                f"  * {vid}:"
            )

            temporal = person.get(
                "temporal_affective_evidence",
                {},
            )

            for view_name in (
                TEMPORAL_VIEW_ORDER
            ):

                view = temporal.get(
                    view_name,
                    {},
                )

                if view.get(
                    "status"
                ) != "ok":

                    lines.append(
                        f"      {view_name}: unavailable."
                    )

                    continue

                rendered = (
                    render_descriptor_list(
                        view.get(
                            "top_descriptors",
                            [],
                        )
                    )
                )

                lines.append(
                    f"      {view_name}: {rendered}."
                )

    else:

        lines.append(
            "- No person-level affective visual evidence available."
        )

    # -------------------------------------------------------------------------
    # Neutral interaction geometry
    # -------------------------------------------------------------------------

    if pair_geometry:

        lines.append(
            "- Measured person-pair visual interaction geometry:"
        )

        for pair in pair_geometry:

            a = pair.get(
                "visual_node_a"
            )

            b = pair.get(
                "visual_node_b"
            )

            lines.append(
                "  * "
                f"{a} <-> {b}: "
                f"co-visible={fmt(pair.get('co_visible_ratio'))}, "
                f"median normalized distance="
                f"{fmt(pair.get('median_normalized_center_distance'))}, "
                f"late-minus-early distance="
                f"{fmt(pair.get('late_minus_early_distance'))}, "
                f"mean bbox IoU="
                f"{fmt(pair.get('mean_bbox_iou'))}, "
                f"P(first left of second)="
                f"{fmt(pair.get('a_left_of_b_fraction'))}, "
                f"P(first above second)="
                f"{fmt(pair.get('a_above_b_fraction'))}."
            )

    else:

        lines.append(
            "- No measurable person-pair geometry available."
        )

    lines.append(
        "- Caution: CLIP affective descriptors are soft visual "
        "compatibility evidence, not verified emotion labels."
    )

    lines.append(
        "- Caution: proximity/co-visibility alone does not prove "
        "conversation, intention, emotion, or social relationship."
    )

    return "\n".join(lines)


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 100)
    print(
        "MER24 S06-v2 - Emotion-Aware Structured Visual Evidence"
    )
    print("=" * 100)

    print()
    print("Scientific-integrity policy:")
    print("  S03 referent candidates used      : YES")
    print("  S04 soft CLIP grounding used      : YES")
    print("  S04 hard Top-1 identity used      : NO")
    print("  S04E temporal affect evidence used: YES")
    print("  S04E hard emotion label used      : NO")
    print("  S05 measurable geometry used      : YES")
    print("  options/answer/solution used      : NO")
    print("  predictions/correctness used      : NO")
    print("  historical node semantic prefix   : HIDDEN")
    print(
        f"  affective descriptors serialized  : Top-{TOP_K_AFFECTIVE_DESCRIPTORS}"
    )
    print()

    s03_rows = load_jsonl(
        S03_PATH
    )

    s04_rows = load_jsonl(
        S04_PATH
    )

    s04e_rows = load_jsonl(
        S04E_PATH
    )

    s05_rows = load_jsonl(
        S05_PATH
    )

    for name, rows in [
        ("S03", s03_rows),
        ("S04", s04_rows),
        ("S04E", s04e_rows),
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

    s04e_index = index_by_sample_id(
        s04e_rows,
        "S04E",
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

    total_affective_nodes = 0
    samples_with_affective_evidence = 0

    total_pair_geometry = 0
    samples_with_pair_geometry = 0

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

            s04e = s04e_index[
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

            # -----------------------------------------------------------------
            # Question referent grounding
            # -----------------------------------------------------------------

            referent_records = []

            for alignment in s03.get(
                "referent_node_alignments",
                [],
            ):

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

                neutral_distribution = []

                for old_node_id, weight in sorted(
                    distribution.items(),
                    key=lambda x: x[1],
                    reverse=True,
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

            # -----------------------------------------------------------------
            # S04E affective nodes
            # -----------------------------------------------------------------

            affective_nodes = (
                build_compact_affective_nodes(
                    neutral_nodes,
                    s04e,
                )
            )

            usable_affective = [
                person
                for person in affective_nodes
                if any(
                    view.get("status") == "ok"
                    for view in person.get(
                        "temporal_affective_evidence",
                        {},
                    ).values()
                )
            ]

            total_affective_nodes += len(
                usable_affective
            )

            if usable_affective:
                samples_with_affective_evidence += 1

            # -----------------------------------------------------------------
            # All neutral measurable person-pair geometry
            # -----------------------------------------------------------------

            pair_geometry = (
                neutralize_pair_geometry(
                    s05,
                    alias_map,
                )
            )

            total_pair_geometry += len(
                pair_geometry
            )

            if pair_geometry:
                samples_with_pair_geometry += 1

            # -----------------------------------------------------------------
            # Evidence status
            # -----------------------------------------------------------------

            has_grounding = any(
                x.get(
                    "visual_node_distribution"
                )
                for x in referent_records
            )

            has_affective = bool(
                usable_affective
            )

            has_geometry = bool(
                pair_geometry
            )

            if (
                has_grounding
                and has_affective
                and has_geometry
            ):
                evidence_status = (
                    "grounding_affect_geometry"
                )

            elif (
                has_grounding
                and has_affective
            ):
                evidence_status = (
                    "grounding_and_affect"
                )

            elif (
                has_affective
                and has_geometry
            ):
                evidence_status = (
                    "affect_and_geometry"
                )

            elif has_affective:
                evidence_status = (
                    "affect_only"
                )

            elif has_grounding:
                evidence_status = (
                    "grounding_only"
                )

            else:
                evidence_status = (
                    "limited_visual_structure"
                )

            evidence_status_counter[
                evidence_status
            ] += 1

            evidence_text = (
                build_evidence_text(
                    s03_row=s03,
                    referent_records=
                        referent_records,
                    affective_nodes=
                        affective_nodes,
                    pair_geometry=
                        pair_geometry,
                )
            )

            outputs.append({
                "schema_version":
                    SCHEMA_VERSION,

                "sample_id":
                    sid,

                "dataset":
                    "MER24",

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

                "temporal_affective_nodes":
                    affective_nodes,

                "person_pair_geometry":
                    pair_geometry,

                "evidence_status":
                    evidence_status,

                "structured_evidence_text":
                    evidence_text,

                "protocol": {
                    "top_k_affective_descriptors":
                        TOP_K_AFFECTIVE_DESCRIPTORS,

                    "temporal_view_order":
                        list(
                            TEMPORAL_VIEW_ORDER
                        ),
                },

                "scientific_integrity": {
                    "question_used":
                        True,

                    "options_used":
                        False,

                    "answer_used":
                        False,

                    "final_answer_used":
                        False,

                    "solution_used":
                        False,

                    "clean_list_used":
                        False,

                    "prediction_used":
                        False,

                    "correctness_used":
                        False,

                    "clip_top1_used_as_hard_identity":
                        False,

                    "clip_affect_top1_used_as_hard_emotion":
                        False,

                    "historical_node_semantic_prefix_exposed":
                        False,

                    "semantic_social_relation_invented":
                        False,

                    "threshold_tuning":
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

        if idx % 25 == 0:

            print(
                f"[{idx}/{EXPECTED_SAMPLES}] "
                f"outputs={len(outputs)} "
                f"errors={len(errors)}"
            )

    if (
        len(outputs)
        +
        len(errors)
        != EXPECTED_SAMPLES
    ):
        raise RuntimeError(
            "Processed sample count mismatch."
        )

    summary = {
        "schema_version":
            "mer24_s06_v2_summary_v1",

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

        "total_affective_person_nodes":
            total_affective_nodes,

        "samples_with_affective_evidence":
            samples_with_affective_evidence,

        "total_person_pair_geometry":
            total_pair_geometry,

        "samples_with_person_pair_geometry":
            samples_with_pair_geometry,

        "protocol": {
            "top_k_affective_descriptors":
                TOP_K_AFFECTIVE_DESCRIPTORS,

            "temporal_views":
                list(
                    TEMPORAL_VIEW_ORDER
                ),

            "options_used_for_evidence":
                False,

            "hard_affective_threshold":
                None,
        },

        "scientific_integrity": {
            "answer_used":
                False,

            "final_answer_used":
                False,

            "solution_used":
                False,

            "clean_list_used":
                False,

            "prediction_used":
                False,

            "correctness_used":
                False,

            "hard_clip_identity_assignment":
                False,

            "hard_emotion_assignment":
                False,

            "historical_question_guided_node_labels_exposed":
                False,

            "high_level_social_relation_generated":
                False,

            "threshold_tuning":
                False,
        },

        "interpretation_note": (
            "S06-v2 combines conservative question referent grounding, "
            "question-independent temporal CLIP affective compatibility "
            "evidence, and measurable person-pair geometry. "
            "Neither affective Top-1 descriptors nor geometry are treated "
            "as verified semantic labels."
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
    print("S06-v2 RESULTS")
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
        "Affective person nodes:",
        total_affective_nodes,
    )

    print(
        "Samples with affective evidence:",
        samples_with_affective_evidence,
    )

    print()

    print(
        "Person-pair geometry records:",
        total_pair_geometry,
    )

    print(
        "Samples with person-pair geometry:",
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
        "[PASS] S06-v2 completed with emotion-aware "
        "structured visual evidence."
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
