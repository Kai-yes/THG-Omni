#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Social-IQ S03-v2
================

Conservative Question Referent -> Existing Person Node Alignment.

Why v2?
-------
S03 originally re-read SAM3 "tracks" directly. S03A showed that this was not
the same representation used by the downstream scene-graph pipeline:

    tracks_after_filter : 6430
    actual tracks read by S03 : 730
    person nodes : 6430

Therefore S03-v2 uses the already-generated full_nodes files as the canonical
visual person-node representation.

Inputs
------
1. S02-v1.3 question-side parser output.
2. Existing frozen full_nodes scene-graph files.

No SAM3 model is executed.

Alignment policy
----------------
SAFE alignment only:

1. One singular question referent + one person node
       -> unique_by_cardinality

2. Explicit person-group referent
       -> all existing person nodes

3. Multiple person nodes + singular referent
       -> unresolved
       -> if referent has a visual descriptor:
          unresolved_requires_attribute_grounding

4. Multiple question referents
       -> node order is NEVER used to assign identity

5. Multiple referents + too few nodes
       -> insufficient_person_nodes

No answer-side information is used.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import json
import re
from pathlib import Path
from collections import Counter


# =============================================================================
# PATHS
# =============================================================================

ROOT = _thg.ROOT

S02_JSONL = (
    ROOT
    / "outputs/social_iq/s02_v13_question_semantics/"
      "social_iq_s02_v13_question_semantics.jsonl"
)

NODES_DIR = (
    ROOT
    / "outputs/video_scene_graph/full_nodes"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/social_iq/s03_v2_node_alignment"
)

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "social_iq_s03_v2_referent_node_alignment.jsonl"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "social_iq_s03_v2_alignment_summary.json"
)

REPORT_TXT = (
    OUTPUT_DIR
    / "social_iq_s03_v2_alignment_report.txt"
)

UNRESOLVED_JSONL = (
    OUTPUT_DIR
    / "social_iq_s03_v2_unresolved_cases.jsonl"
)

ATTRIBUTE_REQUIRED_JSONL = (
    OUTPUT_DIR
    / "social_iq_s03_v2_attribute_grounding_required.jsonl"
)

EXPECTED_SAMPLES = 2737

SCHEMA_VERSION = "social_iq_s03_v2_referent_node_alignment_v1"


# =============================================================================
# IO
# =============================================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(
                    json.loads(line)
                )

            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL line {line_no}: {exc}"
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


# =============================================================================
# TEXT
# =============================================================================

def normalize(text):
    text = str(text or "")
    text = text.replace("’", "'")
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# =============================================================================
# QUESTION REFERENT DESCRIPTOR ANALYSIS
# =============================================================================
#
# IMPORTANT:
# We DO NOT re-extract a long noun phrase from the raw question here.
#
# We inspect only the already-parsed canonical_description from S02-v1.3.
#
# Example:
#
#   canonical_description = "the man in plaid"
#   -> descriptor_type = "in_phrase"
#
# This avoids the greedy regex issue seen previously.
# =============================================================================

def analyze_referent_descriptor(referent):

    description = normalize(
        referent.get(
            "canonical_description",
            "",
        )
    )

    descriptors = []

    # -------------------------------------------------------------------------
    # Prepositional / appearance descriptors
    # -------------------------------------------------------------------------

    match = re.search(
        r"\b(?:man|woman|guy|girl|boy|male|female)\s+in\s+(.+)$",
        description,
        re.I,
    )

    if match:
        value = match.group(1).strip()

        descriptors.append({
            "descriptor_type":
                "in_phrase",

            "value":
                value,

            "source_text":
                description,

            "verified_in_video":
                False,
        })

    match = re.search(
        r"\b(?:man|woman|guy|girl|boy|male|female)\s+with\s+(.+)$",
        description,
        re.I,
    )

    if match:
        value = match.group(1).strip()

        descriptors.append({
            "descriptor_type":
                "with_phrase",

            "value":
                value,

            "source_text":
                description,

            "verified_in_video":
                False,
        })

    match = re.search(
        r"\b(?:man|woman|guy|girl|boy|male|female)\s+wearing\s+(.+)$",
        description,
        re.I,
    )

    if match:
        value = match.group(1).strip()

        descriptors.append({
            "descriptor_type":
                "wearing_phrase",

            "value":
                value,

            "source_text":
                description,

            "verified_in_video":
                False,
        })

    # -------------------------------------------------------------------------
    # Social-role descriptor
    # -------------------------------------------------------------------------

    social_roles = {
        "friend",
        "coworker",
        "co-worker",
        "colleague",
        "boss",
        "employee",
        "teacher",
        "student",
        "doctor",
        "patient",
        "mother",
        "father",
        "mom",
        "dad",
        "brother",
        "sister",
        "son",
        "daughter",
        "boyfriend",
        "girlfriend",
        "husband",
        "wife",
        "partner",
        "sheriff",
        "broker",
        "worker",
        "customer",
    }

    if description in social_roles:

        descriptors.append({
            "descriptor_type":
                "social_role",

            "value":
                description,

            "source_text":
                description,

            "verified_in_video":
                False,
        })

    return descriptors


# =============================================================================
# PERSON NODE READING
# =============================================================================

def get_nodes_path(sample_id):

    return (
        NODES_DIR
        / f"{sample_id}_nodes.json"
    )


def read_person_nodes(path):

    obj = load_json(path)

    all_nodes = obj.get(
        "nodes",
        [],
    )

    person_nodes = []

    for node in all_nodes:

        if not isinstance(node, dict):
            continue

        node_type = normalize(
            node.get(
                "node_type",
                "",
            )
        )

        if node_type != "person":
            continue

        trajectory = node.get(
            "trajectory",
            [],
        )

        if not isinstance(
            trajectory,
            list,
        ):
            trajectory = []

        frames = []

        for observation in trajectory:

            if not isinstance(
                observation,
                dict,
            ):
                continue

            frame = observation.get(
                "frame"
            )

            if isinstance(frame, int):
                frames.append(frame)

        temporal_info = node.get(
            "temporal_info",
            {},
        )

        visual_quality = node.get(
            "visual_quality",
            {},
        )

        person_nodes.append({

            "node_id":
                node.get("node_id"),

            "node_type":
                "person",

            "category":
                node.get(
                    "category",
                    "person",
                ),

            "semantic_category":
                node.get(
                    "semantic_category",
                    "person",
                ),

            "num_observations":
                len(trajectory),

            "frames":
                sorted(
                    set(frames)
                ),

            "first_frame":
                temporal_info.get(
                    "first_frame"
                ),

            "last_frame":
                temporal_info.get(
                    "last_frame"
                ),

            "coverage_ratio":
                temporal_info.get(
                    "coverage_ratio"
                ),

            "quality_score":
                visual_quality.get(
                    "quality_score"
                ),

            "mean_mask_area_ratio":
                visual_quality.get(
                    "mean_mask_area_ratio"
                ),

            "mean_bbox_area_ratio":
                visual_quality.get(
                    "mean_bbox_area_ratio"
                ),
        })

    return {
        "sample_id":
            obj.get("sample_id"),

        "video":
            obj.get("video"),

        "video_meta":
            obj.get(
                "video_meta",
                {},
            ),

        "person_nodes":
            person_nodes,

        "num_person_nodes":
            len(person_nodes),
    }


# =============================================================================
# ALIGNMENT
# =============================================================================

def align_referent(
    referent,
    descriptors,
    person_nodes,
    total_referents,
):

    node_ids = [
        node["node_id"]
        for node in person_nodes
    ]

    n_nodes = len(
        person_nodes
    )

    entity_type = referent.get(
        "entity_type",
        "person",
    )

    number = referent.get(
        "number",
        "singular",
    )

    # -------------------------------------------------------------------------
    # No visual person nodes
    # -------------------------------------------------------------------------

    if n_nodes == 0:

        return {
            "alignment_status":
                "no_person_node",

            "aligned_node_ids":
                [],

            "candidate_node_ids":
                [],

            "alignment_basis":
                "none",

            "reason":
                (
                    "The canonical full_nodes artifact contains no "
                    "person node for this sample."
                ),
        }

    # -------------------------------------------------------------------------
    # Explicit group
    # -------------------------------------------------------------------------

    if (
        entity_type == "person_group"
        or
        number == "plural"
    ):

        return {
            "alignment_status":
                "group_all_person_nodes",

            "aligned_node_ids":
                node_ids,

            "candidate_node_ids":
                node_ids,

            "alignment_basis":
                "explicit_group_reference",

            "reason":
                (
                    "The question referent explicitly denotes a person "
                    "group; all retained person nodes are included."
                ),
        }

    # -------------------------------------------------------------------------
    # One question referent + one person node
    # -------------------------------------------------------------------------

    if (
        total_referents == 1
        and
        n_nodes == 1
    ):

        return {
            "alignment_status":
                "unique_by_cardinality",

            "aligned_node_ids":
                [node_ids[0]],

            "candidate_node_ids":
                [node_ids[0]],

            "alignment_basis":
                "single_referent_single_node",

            "reason":
                (
                    "Exactly one singular question referent and one "
                    "person node exist."
                ),
        }

    # -------------------------------------------------------------------------
    # Multiple referents but too few nodes
    # -------------------------------------------------------------------------

    if (
        total_referents > 1
        and
        n_nodes < total_referents
    ):

        return {
            "alignment_status":
                "insufficient_person_nodes",

            "aligned_node_ids":
                [],

            "candidate_node_ids":
                node_ids,

            "alignment_basis":
                "unresolved",

            "reason":
                (
                    "The number of person nodes is smaller than the "
                    "number of explicit question referents, so identity "
                    "assignment cannot be made safely."
                ),
        }

    # -------------------------------------------------------------------------
    # Descriptive referent + multiple visual candidates
    # -------------------------------------------------------------------------

    if descriptors:

        return {
            "alignment_status":
                "unresolved_requires_attribute_grounding",

            "aligned_node_ids":
                [],

            "candidate_node_ids":
                node_ids,

            "alignment_basis":
                "descriptor_not_verified",

            "reason":
                (
                    "The question referent contains a descriptive cue, "
                    "but existing person nodes do not contain verified "
                    "semantic attributes required to select a node."
                ),
        }

    # -------------------------------------------------------------------------
    # Generic referent + multiple nodes
    # -------------------------------------------------------------------------

    if n_nodes > 1:

        return {
            "alignment_status":
                "unresolved_multiple_person_nodes",

            "aligned_node_ids":
                [],

            "candidate_node_ids":
                node_ids,

            "alignment_basis":
                "unresolved",

            "reason":
                (
                    "Multiple person nodes are available and no safe "
                    "question-side identity cue can uniquely select one."
                ),
        }

    # -------------------------------------------------------------------------
    # One node but multiple referents reaches here
    # -------------------------------------------------------------------------

    return {
        "alignment_status":
            "insufficient_person_nodes",

        "aligned_node_ids":
            [],

        "candidate_node_ids":
            node_ids,

        "alignment_basis":
            "unresolved",

        "reason":
            (
                "Available visual nodes are insufficient for safe "
                "referent-level identity assignment."
            ),
    }


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 100)
    print(
        "Social-IQ S03-v2 - Conservative Question Referent "
        "to Person Node Alignment"
    )
    print("=" * 100)

    print()
    print("Scientific-integrity policy:")
    print("  S02-v1.3 question structure used : YES")
    print("  frozen full_nodes used            : YES")
    print("  raw SAM3 tracks reinterpreted     : NO")
    print("  answer used                       : NO")
    print("  final_answer used                 : NO")
    print("  solution used                     : NO")
    print("  option text used                  : NO")
    print("  prediction/correctness used       : NO")
    print("  node order used as identity       : NO")
    print("  model inference                   : NO")
    print()

    # =========================================================================
    # LOAD
    # =========================================================================

    if not S02_JSONL.exists():

        raise FileNotFoundError(
            f"Missing S02-v1.3 file:\n{S02_JSONL}"
        )

    s02_rows = load_jsonl(
        S02_JSONL
    )

    if len(s02_rows) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES} S02 rows, "
            f"found {len(s02_rows)}"
        )

    # =========================================================================
    # COUNTERS
    # =========================================================================

    outputs = []
    unresolved_outputs = []
    attribute_required_outputs = []

    sample_ids = set()

    person_node_count_counter = Counter()
    alignment_status_counter = Counter()
    referent_count_counter = Counter()

    total_referents = 0

    unique_referents = 0
    group_referents = 0
    unresolved_referents = 0
    attribute_required_referents = 0

    samples_all_resolved = 0
    samples_any_unresolved = 0
    samples_no_referents = 0

    samples_with_descriptive_referent = 0
    descriptive_referent_count = 0

    # =========================================================================
    # PROCESS
    # =========================================================================

    for s02 in s02_rows:

        sample_id = s02.get(
            "sample_id"
        )

        question = s02.get(
            "question",
            "",
        )

        if not sample_id:

            raise RuntimeError(
                "S02 row missing sample_id."
            )

        if sample_id in sample_ids:

            raise RuntimeError(
                f"Duplicate sample_id: {sample_id}"
            )

        sample_ids.add(
            sample_id
        )

        # ---------------------------------------------------------------------
        # Canonical visual nodes
        # ---------------------------------------------------------------------

        nodes_path = get_nodes_path(
            sample_id
        )

        if not nodes_path.exists():

            raise FileNotFoundError(
                f"Missing nodes file:\n{nodes_path}"
            )

        visual = read_person_nodes(
            nodes_path
        )

        person_nodes = visual[
            "person_nodes"
        ]

        person_node_count_counter[
            len(person_nodes)
        ] += 1

        # ---------------------------------------------------------------------
        # Question referents
        # ---------------------------------------------------------------------

        referents = s02.get(
            "question_referents",
            [],
        )

        referent_count_counter[
            len(referents)
        ] += 1

        total_referents += len(
            referents
        )

        if not referents:

            samples_no_referents += 1

        referent_alignments = []

        sample_unresolved = False
        sample_resolved_count = 0
        sample_has_descriptor = False

        for referent in referents:

            descriptors = (
                analyze_referent_descriptor(
                    referent
                )
            )

            if descriptors:

                sample_has_descriptor = True
                descriptive_referent_count += 1

            alignment = align_referent(
                referent=
                    referent,

                descriptors=
                    descriptors,

                person_nodes=
                    person_nodes,

                total_referents=
                    len(referents),
            )

            status = alignment[
                "alignment_status"
            ]

            alignment_status_counter[
                status
            ] += 1

            if status == "unique_by_cardinality":

                unique_referents += 1
                sample_resolved_count += 1

            elif status == "group_all_person_nodes":

                group_referents += 1
                sample_resolved_count += 1

            else:

                unresolved_referents += 1
                sample_unresolved = True

                if (
                    status
                    ==
                    "unresolved_requires_attribute_grounding"
                ):

                    attribute_required_referents += 1

            referent_alignments.append({

                "referent_id":
                    referent.get(
                        "referent_id"
                    ),

                "canonical_description":
                    referent.get(
                        "canonical_description"
                    ),

                "entity_type":
                    referent.get(
                        "entity_type"
                    ),

                "number":
                    referent.get(
                        "number"
                    ),

                "gender_class":
                    referent.get(
                        "gender_class"
                    ),

                "question_mentions":
                    referent.get(
                        "mentions",
                        [],
                    ),

                "grounding_descriptors":
                    descriptors,

                **alignment,
            })

        if sample_has_descriptor:

            samples_with_descriptive_referent += 1

        if referents:

            if sample_unresolved:

                samples_any_unresolved += 1

            elif (
                sample_resolved_count
                ==
                len(referents)
            ):

                samples_all_resolved += 1

        row = {

            "schema_version":
                SCHEMA_VERSION,

            "sample_id":
                sample_id,

            "dataset":
                "social_iq",

            "question":
                question,

            "question_parse_status":
                s02.get(
                    "parse_status"
                ),

            "requested_semantics":
                s02.get(
                    "requested_semantics",
                    [],
                ),

            "query_structure":
                s02.get(
                    "query_structure",
                    {},
                ),

            "question_referents":
                referents,

            "unresolved_question_pronouns":
                s02.get(
                    "unresolved_pronouns",
                    [],
                ),

            "visual_person_nodes": {
                "nodes_file":
                    str(nodes_path),

                "num_person_nodes":
                    len(person_nodes),

                "person_nodes":
                    person_nodes,

                "video":
                    visual.get(
                        "video"
                    ),

                "video_meta":
                    visual.get(
                        "video_meta",
                        {},
                    ),
            },

            "referent_node_alignments":
                referent_alignments,

            "scientific_integrity": {
                "answer_used":
                    False,

                "final_answer_used":
                    False,

                "solution_used":
                    False,

                "option_text_used":
                    False,

                "prediction_used":
                    False,

                "correctness_used":
                    False,

                "person_node_order_used_as_identity":
                    False,

                "semantic_attribute_invented":
                    False,

                "model_inference":
                    False,
            },
        }

        outputs.append(
            row
        )

        if sample_unresolved:

            unresolved_outputs.append(
                row
            )

        if any(
            alignment[
                "alignment_status"
            ]
            ==
            "unresolved_requires_attribute_grounding"

            for alignment
            in referent_alignments
        ):

            attribute_required_outputs.append(
                row
            )

    # =========================================================================
    # VALIDATION
    # =========================================================================

    if len(outputs) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"Output count mismatch: "
            f"{len(outputs)} != {EXPECTED_SAMPLES}"
        )

    if len(sample_ids) != EXPECTED_SAMPLES:

        raise RuntimeError(
            "Sample ID uniqueness check failed."
        )

    # =========================================================================
    # SUMMARY
    # =========================================================================

    summary = {

        "schema_version":
            "social_iq_s03_v2_alignment_summary_v1",

        "sample_count":
            len(outputs),

        "unique_sample_ids":
            len(sample_ids),

        "person_node_count_distribution": {
            str(k): v
            for k, v
            in sorted(
                person_node_count_counter.items()
            )
        },

        "question_referent_count_distribution": {
            str(k): v
            for k, v
            in sorted(
                referent_count_counter.items()
            )
        },

        "total_question_referents":
            total_referents,

        "alignment_status_counts":
            dict(
                alignment_status_counter.most_common()
            ),

        "referent_summary": {

            "unique_by_cardinality":
                unique_referents,

            "group_aligned":
                group_referents,

            "unresolved":
                unresolved_referents,

            "requires_attribute_grounding":
                attribute_required_referents,
        },

        "sample_summary": {

            "all_referents_resolved":
                samples_all_resolved,

            "any_referent_unresolved":
                samples_any_unresolved,

            "no_explicit_question_referent":
                samples_no_referents,

            "with_descriptive_referent":
                samples_with_descriptive_referent,
        },

        "descriptor_summary": {

            "descriptive_referent_count":
                descriptive_referent_count,

            "samples_with_descriptive_referent":
                samples_with_descriptive_referent,
        },

        "scientific_integrity": {

            "answer_used":
                False,

            "solution_used":
                False,

            "option_text_used":
                False,

            "prediction_used":
                False,

            "correctness_used":
                False,

            "raw_sam3_tracks_reinterpreted":
                False,

            "node_order_used_as_identity":
                False,

            "semantic_attribute_invented":
                False,

            "model_inference":
                False,
        },

        "interpretation_note":
            (
                "full_nodes is treated as the canonical person-node "
                "representation because S03A verified consistency "
                "between tracks-after-filter and generated person nodes."
            ),
    }

    # =========================================================================
    # SAVE
    # =========================================================================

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
        UNRESOLVED_JSONL,
        unresolved_outputs,
    )

    save_jsonl(
        ATTRIBUTE_REQUIRED_JSONL,
        attribute_required_outputs,
    )

    # =========================================================================
    # REPORT
    # =========================================================================

    lines = []

    lines.append(
        "=" * 100
    )

    lines.append(
        "Social-IQ S03-v2 - REFERENT / PERSON-NODE ALIGNMENT"
    )

    lines.append(
        "=" * 100
    )

    lines.append("")

    lines.append(
        f"Samples                              : "
        f"{len(outputs)}"
    )

    lines.append(
        f"Total question referents             : "
        f"{total_referents}"
    )

    lines.append("")

    lines.append(
        "Person-node count distribution:"
    )

    for key, value in sorted(
        person_node_count_counter.items()
    ):

        lines.append(
            f"  {key:>2} nodes : {value}"
        )

    lines.append("")

    lines.append(
        "Referent alignment status:"
    )

    for key, value in (
        alignment_status_counter.most_common()
    ):

        lines.append(
            f"  {key:<50} {value}"
        )

    lines.append("")

    lines.append(
        f"Unique-by-cardinality referents      : "
        f"{unique_referents}"
    )

    lines.append(
        f"Group-aligned referents              : "
        f"{group_referents}"
    )

    lines.append(
        f"Unresolved referents                 : "
        f"{unresolved_referents}"
    )

    lines.append(
        f"Need attribute grounding             : "
        f"{attribute_required_referents}"
    )

    lines.append("")

    lines.append(
        f"Samples all referents resolved       : "
        f"{samples_all_resolved}"
    )

    lines.append(
        f"Samples with unresolved referents    : "
        f"{samples_any_unresolved}"
    )

    lines.append(
        f"Samples with no explicit referent    : "
        f"{samples_no_referents}"
    )

    lines.append(
        f"Samples with descriptive referent    : "
        f"{samples_with_descriptive_referent}"
    )

    lines.append("")

    lines.append(
        "Scientific-integrity:"
    )

    lines.append(
        "  answer / solution / options used    : NO"
    )

    lines.append(
        "  predictions / correctness used      : NO"
    )

    lines.append(
        "  node ordering used as identity       : NO"
    )

    lines.append(
        "  semantic person attributes invented  : NO"
    )

    lines.append(
        "  model inference                      : NO"
    )

    lines.append("")

    lines.append(
        "NOTE: unresolved identity is intentionally preserved."
    )

    lines.append(
        "=" * 100
    )

    REPORT_TXT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    # =========================================================================
    # PRINT
    # =========================================================================

    print("=" * 100)
    print("S03-v2 RESULTS")
    print("=" * 100)

    print()

    print(
        "Person node count distribution:"
    )

    for key, value in sorted(
        person_node_count_counter.items()
    ):

        print(
            f"  {key:>2} nodes : {value}"
        )

    print()

    print(
        "Total question referents:",
        total_referents,
    )

    print()

    print(
        "Alignment status:"
    )

    for key, value in (
        alignment_status_counter.most_common()
    ):

        print(
            f"  {key:<50} {value}"
        )

    print()

    print(
        "Unique-by-cardinality referents:",
        unique_referents,
    )

    print(
        "Group-aligned referents:",
        group_referents,
    )

    print(
        "Unresolved referents:",
        unresolved_referents,
    )

    print(
        "Need attribute grounding:",
        attribute_required_referents,
    )

    print()

    print(
        "Samples all referents resolved:",
        samples_all_resolved,
    )

    print(
        "Samples with unresolved referents:",
        samples_any_unresolved,
    )

    print(
        "Samples without explicit referent:",
        samples_no_referents,
    )

    print(
        "Samples with descriptive referent:",
        samples_with_descriptive_referent,
    )

    print()

    print(
        "Output:",
        OUTPUT_JSONL,
    )

    print(
        "Summary:",
        SUMMARY_JSON,
    )

    print(
        "Unresolved:",
        UNRESOLVED_JSONL,
    )

    print(
        "Attribute-required:",
        ATTRIBUTE_REQUIRED_JSONL,
    )

    print()

    print(
        "[PASS] S03-v2 completed using canonical "
        "full_nodes without forced identity assignment."
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
