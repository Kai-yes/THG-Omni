#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Social-IQ S04
=============

Frozen-CLIP visual descriptor grounding over existing SAM3 person nodes.

Goal
----
For descriptive question referents such as:

    "the man in plaid"
    "the woman with glasses"
    "the man in the white robe"

rank existing person nodes using visual crops sampled from each node trajectory.

IMPORTANT
---------
Existing node IDs such as:

    man_1
    woman_1
    girl_1

were produced by question-guided SAM3 prompts.

Therefore their category/name is NOT used as independent visual evidence.

S04 uses only:
    - question referent canonical description
    - person-node trajectory bbox
    - video pixels
    - frozen CLIP similarity

It does NOT use:
    - answer
    - final_answer
    - solution
    - options
    - prediction
    - correctness
    - downstream QA results

No training.
No threshold tuning.
No forced hard identity assignment.

Output is a ranked / soft visual grounding distribution.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import sys
import json
import math
import re
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
from PIL import Image


# =============================================================================
# PATHS
# =============================================================================

ROOT = _thg.ROOT

CLIP_ROOT = _thg.CLIP_SOURCE

S03_JSONL = (
    ROOT
    / "outputs/social_iq/s03_v2_node_alignment/"
      "social_iq_s03_v2_referent_node_alignment.jsonl"
)

NODES_DIR = (
    ROOT
    / "outputs/video_scene_graph/full_nodes"
)

VIDEO_ROOT = _thg.INTENT / 'videos'

OUTPUT_DIR = (
    ROOT
    / "outputs/social_iq/s04_visual_descriptor_grounding"
)

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "social_iq_s04_clip_descriptor_grounding.jsonl"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "social_iq_s04_summary.json"
)

ERROR_JSONL = (
    OUTPUT_DIR
    / "social_iq_s04_errors.jsonl"
)

EXPECTED_SAMPLES = 2737

SCHEMA_VERSION = "social_iq_s04_clip_descriptor_grounding_v1"


# =============================================================================
# FIXED PROTOCOL
# =============================================================================

MODEL_NAME = "ViT-B/32"

# Fixed before seeing downstream QA results.
MAX_CROPS_PER_NODE = 5

# Padding around SAM3 bounding box.
CROP_PADDING_RATIO = 0.08

# No absolute similarity threshold is used.
#
# We produce rankings + softmax-normalized weights only.
SOFTMAX_TEMPERATURE = 1.0


# =============================================================================
# CLIP IMPORT
# =============================================================================

if str(CLIP_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(CLIP_ROOT),
    )

import clip


# =============================================================================
# IO
# =============================================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):

    rows = []

    with open(path, "r", encoding="utf-8") as f:

        for line_no, line in enumerate(
            f,
            start=1,
        ):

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
# TEXT
# =============================================================================

def normalize(text):

    text = str(
        text or ""
    )

    text = text.replace(
        "’",
        "'",
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def build_clip_text(referent):

    description = normalize(
        referent.get(
            "canonical_description",
            "",
        )
    )

    if not description:
        return ""

    #
    # We use the full question-side description.
    #
    # Example:
    #   "the woman with glasses"
    #
    # The prefix makes it grammatically suitable for CLIP.
    #
    return (
        f"a video frame showing {description}"
    )


# =============================================================================
# VIDEO PATH
# =============================================================================

def resolve_video_path(
    visual_person_nodes,
):

    video = str(
        visual_person_nodes.get(
            "video",
            "",
        )
    ).strip()

    if not video:
        return None

    candidates = [

        VIDEO_ROOT
        / video,

        VIDEO_ROOT
        / Path(video).name,

        VIDEO_ROOT
        / "sam3_lowres_full"
        / Path(video).name,
    ]

    for path in candidates:

        if path.exists():
            return path

    return None


# =============================================================================
# NODE TRAJECTORY
# =============================================================================

def load_full_person_nodes(sample_id):

    path = (
        NODES_DIR
        / f"{sample_id}_nodes.json"
    )

    if not path.exists():

        raise FileNotFoundError(
            str(path)
        )

    obj = load_json(
        path
    )

    nodes = []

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

        nodes.append(
            node
        )

    return obj, nodes


# =============================================================================
# REPRESENTATIVE OBSERVATIONS
# =============================================================================

def select_observations(
    trajectory,
    max_count,
):

    if not trajectory:
        return []

    trajectory = sorted(
        trajectory,
        key=lambda x: int(
            x.get(
                "frame",
                0,
            )
        ),
    )

    n = len(
        trajectory
    )

    if n <= max_count:
        return trajectory

    #
    # Deterministic approximately-uniform temporal sampling.
    #
    positions = np.linspace(
        0,
        n - 1,
        max_count,
    )

    indices = []

    for value in positions:

        index = int(
            round(
                float(value)
            )
        )

        if index not in indices:
            indices.append(
                index
            )

    return [
        trajectory[index]
        for index in indices
    ]


# =============================================================================
# FRAME READING
# =============================================================================

def read_frame(
    cap,
    frame_index,
):

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        int(frame_index),
    )

    ok, frame = cap.read()

    if not ok:
        return None

    return frame


def crop_bbox(
    frame,
    bbox,
):

    if frame is None:
        return None

    if not (
        isinstance(bbox, list)
        and len(bbox) == 4
    ):
        return None

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = [
        float(x)
        for x in bbox
    ]

    bw = max(
        1.0,
        x2 - x1,
    )

    bh = max(
        1.0,
        y2 - y1,
    )

    pad_x = (
        bw
        * CROP_PADDING_RATIO
    )

    pad_y = (
        bh
        * CROP_PADDING_RATIO
    )

    x1 = max(
        0,
        int(
            math.floor(
                x1 - pad_x
            )
        ),
    )

    y1 = max(
        0,
        int(
            math.floor(
                y1 - pad_y
            )
        ),
    )

    x2 = min(
        w,
        int(
            math.ceil(
                x2 + pad_x
            )
        ),
    )

    y2 = min(
        h,
        int(
            math.ceil(
                y2 + pad_y
            )
        ),
    )

    if (
        x2 <= x1
        or y2 <= y1
    ):
        return None

    crop = frame[
        y1:y2,
        x1:x2
    ]

    if crop.size == 0:
        return None

    crop = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB,
    )

    return Image.fromarray(
        crop
    )


# =============================================================================
# VISUAL ENCODING
# =============================================================================

@torch.no_grad()
def encode_node(
    node,
    cap,
    model,
    preprocess,
    device,
):

    trajectory = node.get(
        "trajectory",
        [],
    )

    observations = select_observations(
        trajectory,
        MAX_CROPS_PER_NODE,
    )

    image_tensors = []

    used_frames = []

    for observation in observations:

        frame_index = observation.get(
            "frame"
        )

        bbox = observation.get(
            "bbox"
        )

        if not isinstance(
            frame_index,
            int,
        ):
            continue

        frame = read_frame(
            cap,
            frame_index,
        )

        crop = crop_bbox(
            frame,
            bbox,
        )

        if crop is None:
            continue

        image_tensors.append(
            preprocess(
                crop
            )
        )

        used_frames.append(
            frame_index
        )

    if not image_tensors:

        return None

    batch = torch.stack(
        image_tensors,
        dim=0,
    ).to(
        device
    )

    features = model.encode_image(
        batch
    )

    features = features.float()

    features = (
        features
        /
        features.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(
            1e-12
        )
    )

    #
    # Average normalized crop embeddings.
    #
    feature = features.mean(
        dim=0,
        keepdim=True,
    )

    feature = (
        feature
        /
        feature.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(
            1e-12
        )
    )

    return {
        "feature":
            feature,

        "used_frames":
            used_frames,

        "num_crops":
            len(
                used_frames
            ),
    }


@torch.no_grad()
def encode_text(
    text,
    model,
    device,
):

    tokens = clip.tokenize(
        [text]
    ).to(
        device
    )

    feature = model.encode_text(
        tokens
    ).float()

    feature = (
        feature
        /
        feature.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(
            1e-12
        )
    )

    return feature


# =============================================================================
# SOFT WEIGHTS
# =============================================================================

def softmax_weights(scores):

    if not scores:
        return []

    array = np.asarray(
        scores,
        dtype=np.float64,
    )

    array = (
        array
        /
        SOFTMAX_TEMPERATURE
    )

    array = (
        array
        -
        np.max(
            array
        )
    )

    exp = np.exp(
        array
    )

    total = exp.sum()

    if total <= 0:
        return [
            1.0 / len(scores)
            for _ in scores
        ]

    return (
        exp
        /
        total
    ).tolist()


# =============================================================================
# MAIN
# =============================================================================

def main():

    print(
        "=" * 100
    )

    print(
        "Social-IQ S04 - Frozen CLIP Visual Descriptor Grounding"
    )

    print(
        "=" * 100
    )

    print()

    print(
        "Protocol:"
    )

    print(
        f"  CLIP model                 : {MODEL_NAME}"
    )

    print(
        f"  max crops / person node    : {MAX_CROPS_PER_NODE}"
    )

    print(
        f"  crop padding ratio         : {CROP_PADDING_RATIO}"
    )

    print(
        "  hard identity threshold    : NONE"
    )

    print(
        "  answer / options / solution: NOT USED"
    )

    print(
        "  node category used in score: NO"
    )

    print()

    # -------------------------------------------------------------------------
    # Device
    # -------------------------------------------------------------------------

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    # -------------------------------------------------------------------------
    # Load CLIP
    # -------------------------------------------------------------------------

    print(
        "Loading frozen CLIP..."
    )

    model, preprocess = clip.load(
        MODEL_NAME,
        device=device,
        jit=False,
    )

    model.eval()

    for param in model.parameters():
        param.requires_grad = False

    print(
        "[OK] CLIP loaded."
    )

    # -------------------------------------------------------------------------
    # Load S03
    # -------------------------------------------------------------------------

    s03_rows = load_jsonl(
        S03_JSONL
    )

    if len(
        s03_rows
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES}; "
            f"found {len(s03_rows)}"
        )

    outputs = []
    errors = []

    processed_descriptive_referents = 0
    samples_with_descriptor_ranking = 0

    node_embedding_count = 0
    crop_count = 0

    candidate_count_counter = Counter()

    # -------------------------------------------------------------------------
    # Samples
    # -------------------------------------------------------------------------

    for sample_index, s03 in enumerate(
        s03_rows,
        start=1,
    ):

        sample_id = s03[
            "sample_id"
        ]

        question = s03[
            "question"
        ]

        alignments = s03.get(
            "referent_node_alignments",
            [],
        )

        #
        # Only process referents that actually need descriptor grounding.
        #
        target_alignments = [

            x
            for x in alignments

            if (
                x.get(
                    "alignment_status"
                )
                ==
                "unresolved_requires_attribute_grounding"
            )
        ]

        if not target_alignments:

            outputs.append({
                "schema_version":
                    SCHEMA_VERSION,

                "sample_id":
                    sample_id,

                "question":
                    question,

                "status":
                    "not_required",

                "descriptor_groundings":
                    [],
            })

            continue

        # ---------------------------------------------------------------------
        # Load canonical full nodes
        # ---------------------------------------------------------------------

        try:

            node_obj, person_nodes = (
                load_full_person_nodes(
                    sample_id
                )
            )

        except Exception as exc:

            errors.append({
                "sample_id":
                    sample_id,

                "stage":
                    "load_nodes",

                "error":
                    str(exc),
            })

            outputs.append({
                "schema_version":
                    SCHEMA_VERSION,

                "sample_id":
                    sample_id,

                "question":
                    question,

                "status":
                    "error",

                "descriptor_groundings":
                    [],
            })

            continue

        # ---------------------------------------------------------------------
        # Video
        # ---------------------------------------------------------------------

        visual_info = s03.get(
            "visual_person_nodes",
            {},
        )

        video_path = resolve_video_path(
            visual_info
        )

        if (
            video_path is None
            or not video_path.exists()
        ):

            errors.append({
                "sample_id":
                    sample_id,

                "stage":
                    "resolve_video",

                "video":
                    visual_info.get(
                        "video"
                    ),

                "error":
                    "video_not_found",
            })

            outputs.append({
                "schema_version":
                    SCHEMA_VERSION,

                "sample_id":
                    sample_id,

                "question":
                    question,

                "status":
                    "video_not_found",

                "descriptor_groundings":
                    [],
            })

            continue

        cap = cv2.VideoCapture(
            str(video_path)
        )

        if not cap.isOpened():

            errors.append({
                "sample_id":
                    sample_id,

                "stage":
                    "open_video",

                "video_path":
                    str(video_path),

                "error":
                    "cv2_open_failed",
            })

            outputs.append({
                "schema_version":
                    SCHEMA_VERSION,

                "sample_id":
                    sample_id,

                "question":
                    question,

                "status":
                    "video_open_failed",

                "descriptor_groundings":
                    [],
            })

            continue

        # ---------------------------------------------------------------------
        # Encode every person node ONCE for this sample.
        # ---------------------------------------------------------------------

        node_features = {}

        node_metadata = {}

        for node in person_nodes:

            node_id = node.get(
                "node_id"
            )

            if not node_id:
                continue

            encoded = encode_node(
                node=node,
                cap=cap,
                model=model,
                preprocess=preprocess,
                device=device,
            )

            if encoded is None:
                continue

            node_features[
                node_id
            ] = encoded[
                "feature"
            ]

            node_metadata[
                node_id
            ] = {
                "used_frames":
                    encoded[
                        "used_frames"
                    ],

                "num_crops":
                    encoded[
                        "num_crops"
                    ],
            }

            node_embedding_count += 1

            crop_count += encoded[
                "num_crops"
            ]

        cap.release()

        descriptor_groundings = []

        # ---------------------------------------------------------------------
        # Each descriptive question referent
        # ---------------------------------------------------------------------

        for alignment in target_alignments:

            referent_id = alignment.get(
                "referent_id"
            )

            canonical_description = (
                alignment.get(
                    "canonical_description",
                    "",
                )
            )

            candidate_ids = alignment.get(
                "candidate_node_ids",
                [],
            )

            #
            # Do NOT filter candidate_ids by man/woman/girl node prefix.
            #
            valid_candidates = [

                node_id
                for node_id in candidate_ids

                if node_id in node_features
            ]

            candidate_count_counter[
                len(valid_candidates)
            ] += 1

            if not valid_candidates:

                descriptor_groundings.append({

                    "referent_id":
                        referent_id,

                    "canonical_description":
                        canonical_description,

                    "status":
                        "no_visual_candidate_embedding",

                    "clip_text":
                        None,

                    "ranking":
                        [],
                })

                continue

            clip_text = build_clip_text(
                alignment
            )

            if not clip_text:

                descriptor_groundings.append({

                    "referent_id":
                        referent_id,

                    "canonical_description":
                        canonical_description,

                    "status":
                        "empty_descriptor_text",

                    "clip_text":
                        None,

                    "ranking":
                        [],
                })

                continue

            text_feature = encode_text(
                clip_text,
                model,
                device,
            )

            similarities = []

            for node_id in valid_candidates:

                image_feature = (
                    node_features[
                        node_id
                    ]
                )

                similarity = float(
                    (
                        text_feature
                        @
                        image_feature.T
                    )
                    .squeeze()
                    .item()
                )

                similarities.append(
                    (
                        node_id,
                        similarity,
                    )
                )

            similarities.sort(
                key=lambda x: x[1],
                reverse=True,
            )

            raw_scores = [
                x[1]
                for x in similarities
            ]

            weights = softmax_weights(
                raw_scores
            )

            ranking = []

            for rank, (
                (
                    node_id,
                    similarity,
                ),
                weight,
            ) in enumerate(
                zip(
                    similarities,
                    weights,
                ),
                start=1,
            ):

                ranking.append({

                    "rank":
                        rank,

                    "node_id":
                        node_id,

                    "clip_cosine_similarity":
                        round(
                            similarity,
                            8,
                        ),

                    "soft_weight":
                        round(
                            float(weight),
                            8,
                        ),

                    "used_frames":
                        node_metadata[
                            node_id
                        ][
                            "used_frames"
                        ],

                    "num_crops":
                        node_metadata[
                            node_id
                        ][
                            "num_crops"
                        ],
                })

            top1 = (
                ranking[0]
                if ranking
                else None
            )

            top2 = (
                ranking[1]
                if len(ranking) >= 2
                else None
            )

            margin = None

            if (
                top1 is not None
                and
                top2 is not None
            ):

                margin = (
                    top1[
                        "clip_cosine_similarity"
                    ]
                    -
                    top2[
                        "clip_cosine_similarity"
                    ]
                )

            descriptor_groundings.append({

                "referent_id":
                    referent_id,

                "canonical_description":
                    canonical_description,

                "source_descriptors":
                    alignment.get(
                        "grounding_descriptors",
                        [],
                    ),

                "status":
                    "ranked",

                "clip_text":
                    clip_text,

                "candidate_count":
                    len(
                        ranking
                    ),

                "ranking":
                    ranking,

                "top1_node_id":
                    (
                        top1[
                            "node_id"
                        ]
                        if top1
                        else None
                    ),

                "top1_top2_margin":
                    (
                        round(
                            float(
                                margin
                            ),
                            8,
                        )
                        if margin is not None
                        else None
                    ),

                #
                # Critical:
                # Top-1 is a ranking result, NOT a verified identity label.
                #
                "hard_identity_assignment":
                    None,

                "hard_assignment_used":
                    False,
            })

            processed_descriptive_referents += 1

        outputs.append({

            "schema_version":
                SCHEMA_VERSION,

            "sample_id":
                sample_id,

            "question":
                question,

            "video_path":
                str(
                    video_path
                ),

            "status":
                "ok",

            "descriptor_groundings":
                descriptor_groundings,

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

                "node_prompt_category_used_in_clip_score":
                    False,

                "hard_identity_threshold_used":
                    False,

                "model_trained":
                    False,

                "clip_frozen":
                    True,
            },
        })

        if descriptor_groundings:
            samples_with_descriptor_ranking += 1

        if (
            sample_index % 100
            == 0
        ):

            print(
                f"[{sample_index}/{EXPECTED_SAMPLES}] "
                f"descriptor referents="
                f"{processed_descriptive_referents}"
            )

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    if len(
        outputs
    ) != EXPECTED_SAMPLES:

        raise RuntimeError(
            "Output count mismatch."
        )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    status_counter = Counter(
        x["status"]
        for x in outputs
    )

    summary = {

        "schema_version":
            "social_iq_s04_summary_v1",

        "sample_count":
            len(outputs),

        "sample_status_counts":
            dict(
                status_counter.most_common()
            ),

        "processed_descriptive_referents":
            processed_descriptive_referents,

        "samples_with_descriptor_ranking":
            samples_with_descriptor_ranking,

        "node_embeddings_computed":
            node_embedding_count,

        "total_visual_crops_used":
            crop_count,

        "candidate_count_distribution": {
            str(k): v
            for k, v
            in sorted(
                candidate_count_counter.items()
            )
        },

        "error_count":
            len(errors),

        "protocol": {

            "clip_model":
                MODEL_NAME,

            "max_crops_per_node":
                MAX_CROPS_PER_NODE,

            "crop_padding_ratio":
                CROP_PADDING_RATIO,

            "softmax_temperature":
                SOFTMAX_TEMPERATURE,

            "hard_similarity_threshold":
                None,
        },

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

            "node_category_used_as_visual_identity":
                False,

            "model_training":
                False,

            "threshold_tuning":
                False,
        },

        "interpretation_note":
            (
                "CLIP top-1 node is a visual ranking result, not "
                "ground-truth identity. No hard assignment threshold "
                "is defined at S04."
            ),
    }

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Final output
    # -------------------------------------------------------------------------

    print()
    print("=" * 100)
    print("S04 RESULTS")
    print("=" * 100)

    print()

    print(
        "Sample status:",
        dict(
            status_counter.most_common()
        ),
    )

    print(
        "Processed descriptive referents:",
        processed_descriptive_referents,
    )

    print(
        "Samples with descriptor ranking:",
        samples_with_descriptor_ranking,
    )

    print(
        "Node embeddings computed:",
        node_embedding_count,
    )

    print(
        "Visual crops used:",
        crop_count,
    )

    print(
        "Errors:",
        len(errors),
    )

    print()

    print(
        "Candidate-count distribution:",
        dict(
            sorted(
                candidate_count_counter.items()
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
        "[PASS] S04 completed with frozen CLIP and "
        "without answer-side information or hard identity tuning."
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
