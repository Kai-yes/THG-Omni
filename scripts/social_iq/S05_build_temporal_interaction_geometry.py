#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Social-IQ S05
=============

Question-independent person-person temporal geometry graph.

Input
-----
Existing frozen:
    outputs/video_scene_graph/full_nodes/*_nodes.json

Output
------
For every pair of person nodes:

- temporal co-visibility
- center-distance trajectory
- scale-normalized distance
- bbox overlap (IoU)
- relative horizontal / vertical ordering
- early-vs-late distance change

Scientific integrity
--------------------
S05 does NOT use:
- question semantics
- answer
- options
- solution
- predictions
- correctness
- CLIP top-1 identity assignment

It also does NOT infer high-level semantic relations such as:
- talks_to
- likes
- dislikes
- intends
- feels

Only measurable trajectory geometry is produced.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import json
import math
from pathlib import Path
from itertools import combinations
from collections import Counter

import numpy as np


# =============================================================================
# PATHS
# =============================================================================

ROOT = _thg.ROOT

NODE_DIR = (
    ROOT
    / "outputs/video_scene_graph/full_nodes"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/social_iq/s05_temporal_interaction_geometry"
)

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "social_iq_s05_temporal_interaction_geometry.jsonl"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "social_iq_s05_summary.json"
)

ERROR_JSONL = (
    OUTPUT_DIR
    / "social_iq_s05_errors.jsonl"
)

EXPECTED_SAMPLES = 2737

SCHEMA_VERSION = (
    "social_iq_s05_temporal_interaction_geometry_v1"
)


# =============================================================================
# IO
# =============================================================================

def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


def save_json(path, obj):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = Path(
        str(path) + ".tmp"
    )

    with open(
        tmp,
        "w",
        encoding="utf-8",
    ) as f:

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

    tmp = Path(
        str(path) + ".tmp"
    )

    with open(
        tmp,
        "w",
        encoding="utf-8",
    ) as f:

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
# BASIC GEOMETRY
# =============================================================================

def valid_bbox(bbox):

    if not (
        isinstance(bbox, list)
        and len(bbox) == 4
    ):
        return False

    try:
        x1, y1, x2, y2 = [
            float(x)
            for x in bbox
        ]

    except Exception:
        return False

    return (
        x2 > x1
        and y2 > y1
    )


def bbox_center(bbox):

    x1, y1, x2, y2 = [
        float(x)
        for x in bbox
    ]

    return (
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0,
    )


def bbox_area(bbox):

    x1, y1, x2, y2 = [
        float(x)
        for x in bbox
    ]

    return max(
        0.0,
        x2 - x1,
    ) * max(
        0.0,
        y2 - y1,
    )


def bbox_iou(a, b):

    ax1, ay1, ax2, ay2 = [
        float(x)
        for x in a
    ]

    bx1, by1, bx2, by2 = [
        float(x)
        for x in b
    ]

    ix1 = max(
        ax1,
        bx1,
    )

    iy1 = max(
        ay1,
        by1,
    )

    ix2 = min(
        ax2,
        bx2,
    )

    iy2 = min(
        ay2,
        by2,
    )

    iw = max(
        0.0,
        ix2 - ix1,
    )

    ih = max(
        0.0,
        iy2 - iy1,
    )

    intersection = (
        iw
        * ih
    )

    union = (
        bbox_area(a)
        +
        bbox_area(b)
        -
        intersection
    )

    if union <= 0:
        return 0.0

    return (
        intersection
        /
        union
    )


def euclidean_distance(p1, p2):

    dx = (
        float(p1[0])
        -
        float(p2[0])
    )

    dy = (
        float(p1[1])
        -
        float(p2[1])
    )

    return math.sqrt(
        dx * dx
        +
        dy * dy
    )


def normalized_center_distance(
    bbox_a,
    bbox_b,
):

    ca = bbox_center(
        bbox_a
    )

    cb = bbox_center(
        bbox_b
    )

    distance = euclidean_distance(
        ca,
        cb,
    )

    #
    # Normalize by characteristic person size.
    #
    # This avoids using absolute pixel distance across videos of
    # different resolutions.
    #
    scale_a = math.sqrt(
        max(
            bbox_area(
                bbox_a
            ),
            1e-12,
        )
    )

    scale_b = math.sqrt(
        max(
            bbox_area(
                bbox_b
            ),
            1e-12,
        )
    )

    scale = (
        scale_a
        +
        scale_b
    ) / 2.0

    if scale <= 0:
        return None

    return (
        distance
        /
        scale
    )


# =============================================================================
# TRAJECTORY
# =============================================================================

def trajectory_by_frame(node):

    result = {}

    trajectory = node.get(
        "trajectory",
        [],
    )

    if not isinstance(
        trajectory,
        list,
    ):
        return result

    for observation in trajectory:

        if not isinstance(
            observation,
            dict,
        ):
            continue

        frame = observation.get(
            "frame"
        )

        bbox = observation.get(
            "bbox"
        )

        if not isinstance(
            frame,
            int,
        ):
            continue

        if not valid_bbox(
            bbox
        ):
            continue

        result[
            frame
        ] = {
            "frame":
                frame,

            "bbox":
                [
                    float(x)
                    for x in bbox
                ],
        }

    return result


# =============================================================================
# STATISTICS
# =============================================================================

def safe_mean(values):

    if not values:
        return None

    return float(
        np.mean(
            values
        )
    )


def safe_median(values):

    if not values:
        return None

    return float(
        np.median(
            values
        )
    )


def safe_min(values):

    if not values:
        return None

    return float(
        np.min(
            values
        )
    )


def safe_max(values):

    if not values:
        return None

    return float(
        np.max(
            values
        )
    )


def round_or_none(
    value,
    digits=8,
):

    if value is None:
        return None

    return round(
        float(value),
        digits,
    )


# =============================================================================
# PAIR ANALYSIS
# =============================================================================

def analyze_pair(
    node_a,
    node_b,
):

    id_a = node_a.get(
        "node_id"
    )

    id_b = node_b.get(
        "node_id"
    )

    traj_a = trajectory_by_frame(
        node_a
    )

    traj_b = trajectory_by_frame(
        node_b
    )

    frames_a = set(
        traj_a.keys()
    )

    frames_b = set(
        traj_b.keys()
    )

    common_frames = sorted(
        frames_a
        &
        frames_b
    )

    union_frames = sorted(
        frames_a
        |
        frames_b
    )

    if union_frames:

        co_visible_ratio = (
            len(common_frames)
            /
            len(union_frames)
        )

    else:

        co_visible_ratio = 0.0

    measurements = []

    normalized_distances = []

    raw_distances = []

    ious = []

    left_votes = 0
    right_votes = 0

    above_votes = 0
    below_votes = 0

    for frame in common_frames:

        bbox_a = traj_a[
            frame
        ][
            "bbox"
        ]

        bbox_b = traj_b[
            frame
        ][
            "bbox"
        ]

        center_a = bbox_center(
            bbox_a
        )

        center_b = bbox_center(
            bbox_b
        )

        raw_distance = (
            euclidean_distance(
                center_a,
                center_b,
            )
        )

        norm_distance = (
            normalized_center_distance(
                bbox_a,
                bbox_b,
            )
        )

        iou = bbox_iou(
            bbox_a,
            bbox_b,
        )

        dx = (
            center_a[0]
            -
            center_b[0]
        )

        dy = (
            center_a[1]
            -
            center_b[1]
        )

        if dx < 0:
            left_votes += 1

        elif dx > 0:
            right_votes += 1

        if dy < 0:
            above_votes += 1

        elif dy > 0:
            below_votes += 1

        raw_distances.append(
            raw_distance
        )

        if norm_distance is not None:

            normalized_distances.append(
                norm_distance
            )

        ious.append(
            iou
        )

        measurements.append({

            "frame":
                frame,

            "center_distance_px":
                round_or_none(
                    raw_distance
                ),

            "normalized_center_distance":
                round_or_none(
                    norm_distance
                ),

            "bbox_iou":
                round_or_none(
                    iou
                ),

            "a_left_of_b":
                bool(
                    dx < 0
                ),

            "a_right_of_b":
                bool(
                    dx > 0
                ),

            "a_above_b":
                bool(
                    dy < 0
                ),

            "a_below_b":
                bool(
                    dy > 0
                ),
        })

    # -------------------------------------------------------------------------
    # Temporal distance trend
    # -------------------------------------------------------------------------

    early_median = None
    late_median = None
    distance_change = None

    if len(
        normalized_distances
    ) >= 2:

        n = len(
            normalized_distances
        )

        segment_size = max(
            1,
            n // 3,
        )

        early_values = (
            normalized_distances[
                :segment_size
            ]
        )

        late_values = (
            normalized_distances[
                -segment_size:
            ]
        )

        early_median = (
            safe_median(
                early_values
            )
        )

        late_median = (
            safe_median(
                late_values
            )
        )

        #
        # Positive:
        #     pair became farther apart.
        #
        # Negative:
        #     pair became closer.
        #
        distance_change = (
            late_median
            -
            early_median
        )

    n_common = len(
        common_frames
    )

    if n_common > 0:

        left_fraction = (
            left_votes
            /
            n_common
        )

        right_fraction = (
            right_votes
            /
            n_common
        )

        above_fraction = (
            above_votes
            /
            n_common
        )

        below_fraction = (
            below_votes
            /
            n_common
        )

        overlap_fraction = (
            sum(
                value > 0
                for value
                in ious
            )
            /
            n_common
        )

    else:

        left_fraction = 0.0
        right_fraction = 0.0

        above_fraction = 0.0
        below_fraction = 0.0

        overlap_fraction = 0.0

    return {

        "node_a":
            id_a,

        "node_b":
            id_b,

        "temporal_support": {

            "num_frames_a":
                len(
                    frames_a
                ),

            "num_frames_b":
                len(
                    frames_b
                ),

            "num_co_visible_frames":
                len(
                    common_frames
                ),

            "num_union_frames":
                len(
                    union_frames
                ),

            "co_visible_ratio":
                round_or_none(
                    co_visible_ratio
                ),

            "first_co_visible_frame":
                (
                    common_frames[0]
                    if common_frames
                    else None
                ),

            "last_co_visible_frame":
                (
                    common_frames[-1]
                    if common_frames
                    else None
                ),
        },

        "distance_summary": {

            "mean_center_distance_px":
                round_or_none(
                    safe_mean(
                        raw_distances
                    )
                ),

            "mean_normalized_center_distance":
                round_or_none(
                    safe_mean(
                        normalized_distances
                    )
                ),

            "median_normalized_center_distance":
                round_or_none(
                    safe_median(
                        normalized_distances
                    )
                ),

            "min_normalized_center_distance":
                round_or_none(
                    safe_min(
                        normalized_distances
                    )
                ),

            "max_normalized_center_distance":
                round_or_none(
                    safe_max(
                        normalized_distances
                    )
                ),

            "early_median_normalized_distance":
                round_or_none(
                    early_median
                ),

            "late_median_normalized_distance":
                round_or_none(
                    late_median
                ),

            "late_minus_early_distance":
                round_or_none(
                    distance_change
                ),

            "interpretation":
                (
                    "negative means closer over time; "
                    "positive means farther over time"
                ),
        },

        "overlap_summary": {

            "mean_bbox_iou":
                round_or_none(
                    safe_mean(
                        ious
                    )
                ),

            "max_bbox_iou":
                round_or_none(
                    safe_max(
                        ious
                    )
                ),

            "positive_iou_frame_fraction":
                round_or_none(
                    overlap_fraction
                ),
        },

        "relative_position_summary": {

            "a_left_of_b_fraction":
                round_or_none(
                    left_fraction
                ),

            "a_right_of_b_fraction":
                round_or_none(
                    right_fraction
                ),

            "a_above_b_fraction":
                round_or_none(
                    above_fraction
                ),

            "a_below_b_fraction":
                round_or_none(
                    below_fraction
                ),
        },

        "frame_measurements":
            measurements,
    }


# =============================================================================
# MAIN
# =============================================================================

def main():

    print(
        "=" * 100
    )

    print(
        "Social-IQ S05 - Person-Person Temporal Interaction Geometry"
    )

    print(
        "=" * 100
    )

    print()

    print(
        "Scientific-integrity policy:"
    )

    print(
        "  full_nodes trajectories used     : YES"
    )

    print(
        "  question used                    : NO"
    )

    print(
        "  answer/options/solution used     : NO"
    )

    print(
        "  CLIP top-1 identity used         : NO"
    )

    print(
        "  correctness/predictions used     : NO"
    )

    print(
        "  high-level social relation guessed: NO"
    )

    print()

    node_files = sorted(
        NODE_DIR.glob(
            "social_iq_*_nodes.json"
        )
    )

    if len(
        node_files
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES} node files; "
            f"found {len(node_files)}"
        )

    outputs = []
    errors = []

    person_count_counter = Counter()
    pair_count_counter = Counter()

    total_person_nodes = 0
    total_pairs = 0
    total_pairs_with_covisibility = 0
    total_frame_measurements = 0

    samples_with_pair = 0
    samples_without_pair = 0

    for index, path in enumerate(
        node_files,
        start=1,
    ):

        try:

            obj = load_json(
                path
            )

            sample_id = obj.get(
                "sample_id",
                path.name.replace(
                    "_nodes.json",
                    "",
                ),
            )

            person_nodes = []

            for node in obj.get(
                "nodes",
                [],
            ):

                if not isinstance(
                    node,
                    dict,
                ):
                    continue

                if (
                    str(
                        node.get(
                            "node_type",
                            "",
                        )
                    ).lower()
                    != "person"
                ):
                    continue

                person_nodes.append(
                    node
                )

            num_people = len(
                person_nodes
            )

            person_count_counter[
                num_people
            ] += 1

            total_person_nodes += (
                num_people
            )

            pairs = []

            for node_a, node_b in combinations(
                person_nodes,
                2,
            ):

                pair = analyze_pair(
                    node_a,
                    node_b,
                )

                pairs.append(
                    pair
                )

                total_pairs += 1

                n_common = (
                    pair[
                        "temporal_support"
                    ][
                        "num_co_visible_frames"
                    ]
                )

                if n_common > 0:

                    total_pairs_with_covisibility += 1

                total_frame_measurements += len(
                    pair[
                        "frame_measurements"
                    ]
                )

            pair_count_counter[
                len(pairs)
            ] += 1

            if pairs:

                samples_with_pair += 1

            else:

                samples_without_pair += 1

            outputs.append({

                "schema_version":
                    SCHEMA_VERSION,

                "sample_id":
                    sample_id,

                "dataset":
                    "social_iq",

                "num_person_nodes":
                    num_people,

                #
                # Historical IDs are preserved only as identifiers.
                # Their man/woman/girl prefix is NOT used as visual
                # classification evidence here.
                #
                "person_node_ids":
                    [
                        node.get(
                            "node_id"
                        )
                        for node
                        in person_nodes
                    ],

                "num_person_pairs":
                    len(
                        pairs
                    ),

                "person_pair_geometry":
                    pairs,

                "scientific_integrity": {

                    "question_used":
                        False,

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

                    "node_category_used_as_identity":
                        False,

                    "clip_top1_used_as_identity":
                        False,

                    "semantic_interaction_invented":
                        False,
                },
            })

        except Exception as exc:

            errors.append({

                "file":
                    str(path),

                "error":
                    str(exc),
            })

        if (
            index % 300
            == 0
        ):

            print(
                f"[{index}/{EXPECTED_SAMPLES}] "
                f"pairs={total_pairs}"
            )

    if len(
        outputs
    ) + len(
        errors
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            "Processed-file count mismatch."
        )

    summary = {

        "schema_version":
            "social_iq_s05_summary_v1",

        "expected_samples":
            EXPECTED_SAMPLES,

        "successful_samples":
            len(
                outputs
            ),

        "error_count":
            len(
                errors
            ),

        "total_person_nodes":
            total_person_nodes,

        "total_person_pairs":
            total_pairs,

        "pairs_with_temporal_covisibility":
            total_pairs_with_covisibility,

        "total_pair_frame_measurements":
            total_frame_measurements,

        "samples_with_at_least_one_pair":
            samples_with_pair,

        "samples_without_person_pair":
            samples_without_pair,

        "person_node_count_distribution": {
            str(k): v
            for k, v
            in sorted(
                person_count_counter.items()
            )
        },

        "pair_count_distribution": {
            str(k): v
            for k, v
            in sorted(
                pair_count_counter.items()
            )
        },

        "scientific_integrity": {

            "question_used":
                False,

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

            "clip_hard_identity_used":
                False,

            "high_level_social_relation_generated":
                False,
        },

        "interpretation_note":
            (
                "S05 contains only measurable temporal geometry. "
                "A negative late-minus-early normalized distance "
                "means two person nodes became closer; a positive "
                "value means they became farther apart."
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
    print(
        "=" * 100
    )

    print(
        "S05 RESULTS"
    )

    print(
        "=" * 100
    )

    print()

    print(
        "Successful samples:",
        len(
            outputs
        ),
    )

    print(
        "Errors:",
        len(
            errors
        ),
    )

    print()

    print(
        "Total person nodes:",
        total_person_nodes,
    )

    print(
        "Total person pairs:",
        total_pairs,
    )

    print(
        "Pairs with temporal co-visibility:",
        total_pairs_with_covisibility,
    )

    print(
        "Pair-frame measurements:",
        total_frame_measurements,
    )

    print()

    print(
        "Samples with person pair:",
        samples_with_pair,
    )

    print(
        "Samples without person pair:",
        samples_without_pair,
    )

    print()

    print(
        "Person-node distribution:",
        dict(
            sorted(
                person_count_counter.items()
            )
        ),
    )

    print(
        "Pair-count distribution:",
        dict(
            sorted(
                pair_count_counter.items()
            )
        ),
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
        "[PASS] S05 completed using trajectory geometry only."
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()
