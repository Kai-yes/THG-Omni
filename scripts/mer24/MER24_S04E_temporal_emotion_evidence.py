#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MER24 S04E
===========

Frozen-CLIP temporal emotion-aware visual evidence over existing SAM3
person trajectories.

Purpose
-------
For every existing SAM3 person node, extract question-independent visual
state evidence over four fixed temporal views:

    early / middle / late / global

Scientific-integrity constraints
--------------------------------
S04E does NOT use:
- question
- options
- answer
- final_answer
- solution
- clean_list
- prediction
- correctness
- downstream QA results

No training.
No threshold tuning.
No hard emotion classification.

CLIP scores are treated as soft visual descriptor compatibility evidence,
not ground-truth emotion labels.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import sys
import json
import math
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

NODES_DIR = (
    ROOT
    / "outputs/video_scene_graph/full_nodes"
)

VIDEO_ROOT = _thg.INTENT / 'videos'

OUTPUT_DIR = (
    ROOT
    / "outputs/mer24/s04e_temporal_emotion_evidence"
)

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "mer24_s04e_temporal_emotion_evidence.jsonl"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "mer24_s04e_summary.json"
)

ERROR_JSONL = (
    OUTPUT_DIR
    / "mer24_s04e_errors.jsonl"
)

EXPECTED_SAMPLES = 150

SCHEMA_VERSION = (
    "mer24_s04e_temporal_emotion_evidence_v1"
)


# =============================================================================
# FIXED PROTOCOL
# =============================================================================

MODEL_NAME = "ViT-B/32"

# Same per-view crop budget as the frozen S04 node encoder.
MAX_CROPS_PER_VIEW = 5

# Same bbox padding as frozen S04.
CROP_PADDING_RATIO = 0.08

SOFTMAX_TEMPERATURE = 1.0

TEMPORAL_VIEWS = (
    "early",
    "middle",
    "late",
    "global",
)

EMOTION_VOCABULARY_VERSION = "mer24_emotion_vocab_v1"

# Fixed before downstream MER24 A/B/C QA evaluation.
#
# These are generic visual-affective descriptors and are not taken from
# any individual sample's answer options.
EMOTION_DESCRIPTORS = (
    "neutral",
    "happy",
    "amused",
    "excited",
    "surprised",
    "sad",
    "distressed",
    "angry",
    "irritated",
    "fearful",
    "anxious",
    "worried",
    "confused",
    "calm",
    "tense",
    "disgusted",
)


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
# NODE / VIDEO
# =============================================================================

def load_full_person_nodes(sample_id):

    path = (
        NODES_DIR
        / f"{sample_id}_nodes.json"
    )

    if not path.exists():
        raise FileNotFoundError(str(path))

    obj = load_json(path)

    nodes = []

    for node in obj.get("nodes", []):

        if not isinstance(node, dict):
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

        nodes.append(node)

    return obj, nodes


def resolve_video_path(node_obj):

    video = str(
        node_obj.get(
            "video",
            "",
        )
    ).strip()

    if not video:
        return None

    candidates = [
        VIDEO_ROOT / video,
        VIDEO_ROOT / Path(video).name,
        VIDEO_ROOT / "sam3_lowres_full" / Path(video).name,
    ]

    for path in candidates:
        if path.exists():
            return path

    return None


# =============================================================================
# TRAJECTORY
# =============================================================================

def clean_trajectory(trajectory):

    clean = []

    for observation in trajectory or []:

        if not isinstance(observation, dict):
            continue

        frame = observation.get("frame")
        bbox = observation.get("bbox")

        if not isinstance(frame, int):
            continue

        if not (
            isinstance(bbox, list)
            and len(bbox) == 4
        ):
            continue

        try:
            bbox = [
                float(x)
                for x in bbox
            ]
        except Exception:
            continue

        if not all(
            math.isfinite(x)
            for x in bbox
        ):
            continue

        if (
            bbox[2] <= bbox[0]
            or bbox[3] <= bbox[1]
        ):
            continue

        item = dict(observation)
        item["bbox"] = bbox

        clean.append(item)

    clean.sort(
        key=lambda x: x["frame"]
    )

    return clean


def split_temporal_views(trajectory):
    """
    Split by observation order, not absolute video frame index.

    Every valid trajectory observation belongs to exactly one of:
        early / middle / late

    global contains the full valid trajectory.

    np.array_split is deterministic and preserves temporal order.
    """

    trajectory = clean_trajectory(
        trajectory
    )

    if not trajectory:
        return {
            name: []
            for name in TEMPORAL_VIEWS
        }

    indices = np.arange(
        len(trajectory)
    )

    chunks = np.array_split(
        indices,
        3,
    )

    early = [
        trajectory[int(i)]
        for i in chunks[0]
    ]

    middle = [
        trajectory[int(i)]
        for i in chunks[1]
    ]

    late = [
        trajectory[int(i)]
        for i in chunks[2]
    ]

    return {
        "early": early,
        "middle": middle,
        "late": late,
        "global": trajectory,
    }


def select_observations(
    observations,
    max_count,
):

    if not observations:
        return []

    observations = sorted(
        observations,
        key=lambda x: int(
            x.get("frame", 0)
        ),
    )

    n = len(observations)

    if n <= max_count:
        return observations

    positions = np.linspace(
        0,
        n - 1,
        max_count,
    )

    indices = []

    for value in positions:

        index = int(
            round(float(value))
        )

        if index not in indices:
            indices.append(index)

    return [
        observations[index]
        for index in indices
    ]


# =============================================================================
# FRAME / CROP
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

    return Image.fromarray(crop)


# =============================================================================
# CLIP
# =============================================================================

@torch.no_grad()
def encode_observations(
    observations,
    cap,
    model,
    preprocess,
    device,
):

    selected = select_observations(
        observations,
        MAX_CROPS_PER_VIEW,
    )

    image_tensors = []
    used_frames = []

    for observation in selected:

        frame_index = observation.get(
            "frame"
        )

        bbox = observation.get(
            "bbox"
        )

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
            preprocess(crop)
        )

        used_frames.append(
            int(frame_index)
        )

    if not image_tensors:
        return None

    batch = torch.stack(
        image_tensors,
        dim=0,
    ).to(device)

    features = model.encode_image(
        batch
    ).float()

    features = (
        features
        /
        features.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-12)
    )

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
        ).clamp_min(1e-12)
    )

    return {
        "feature": feature,
        "used_frames": used_frames,
        "num_crops": len(used_frames),
    }


@torch.no_grad()
def encode_emotion_texts(
    model,
    device,
):

    # Same fixed prompt form for every sample.
    texts = [
        f"a video frame showing a person who appears {descriptor}"
        for descriptor in EMOTION_DESCRIPTORS
    ]

    tokens = clip.tokenize(
        texts
    ).to(device)

    features = model.encode_text(
        tokens
    ).float()

    features = (
        features
        /
        features.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-12)
    )

    return texts, features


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
        np.max(array)
    )

    exp = np.exp(array)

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


@torch.no_grad()
def build_emotion_distribution(
    image_feature,
    text_features,
):

    similarities = (
        image_feature
        @ text_features.T
    ).squeeze(0)

    scores = [
        float(x)
        for x in similarities.detach().cpu().tolist()
    ]

    weights = softmax_weights(
        scores
    )

    records = []

    for descriptor, score, weight in zip(
        EMOTION_DESCRIPTORS,
        scores,
        weights,
    ):

        records.append({
            "descriptor": descriptor,
            "clip_cosine_similarity":
                round(score, 8),
            "soft_weight":
                round(float(weight), 8),
        })

    records.sort(
        key=lambda x:
            x["clip_cosine_similarity"],
        reverse=True,
    )

    for rank, item in enumerate(
        records,
        start=1,
    ):
        item["rank"] = rank

    return records


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 100)
    print(
        "MER24 S04E - Frozen CLIP Temporal Emotion-Aware Visual Evidence"
    )
    print("=" * 100)

    print()
    print("Frozen protocol:")
    print(
        f"  CLIP model                 : {MODEL_NAME}"
    )
    print(
        f"  emotion vocabulary         : {EMOTION_VOCABULARY_VERSION}"
    )
    print(
        f"  emotion descriptors        : {len(EMOTION_DESCRIPTORS)}"
    )
    print(
        f"  temporal views             : {TEMPORAL_VIEWS}"
    )
    print(
        f"  max crops / temporal view  : {MAX_CROPS_PER_VIEW}"
    )
    print(
        f"  crop padding ratio         : {CROP_PADDING_RATIO}"
    )
    print(
        "  hard emotion threshold     : NONE"
    )
    print(
        "  question/options/answer    : NOT USED"
    )
    print(
        "  solution/clean_list        : NOT USED"
    )
    print(
        "  correctness/predictions    : NOT USED"
    )
    print()

    node_files = sorted(
        NODES_DIR.glob(
            "MER24_*_nodes.json"
        )
    )

    if len(node_files) != EXPECTED_SAMPLES:
        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES} MER24 node files; "
            f"found {len(node_files)}"
        )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)
    print("Loading frozen CLIP...")

    model, preprocess = clip.load(
        MODEL_NAME,
        device=device,
        jit=False,
    )

    model.eval()

    for param in model.parameters():
        param.requires_grad = False

    clip_texts, text_features = (
        encode_emotion_texts(
            model=model,
            device=device,
        )
    )

    print("[OK] CLIP loaded.")
    print()

    outputs = []
    errors = []

    person_count_distribution = Counter()
    status_counter = Counter()

    total_person_nodes = 0
    encoded_person_nodes = 0
    total_visual_crops = 0

    view_success_counter = Counter()
    view_crop_counter = Counter()

    for sample_index, node_file in enumerate(
        node_files,
        start=1,
    ):

        sample_id = node_file.name.replace(
            "_nodes.json",
            "",
        )

        try:

            node_obj, person_nodes = (
                load_full_person_nodes(
                    sample_id
                )
            )

            person_count_distribution[
                len(person_nodes)
            ] += 1

            total_person_nodes += len(
                person_nodes
            )

            video_path = resolve_video_path(
                node_obj
            )

            if (
                video_path is None
                or not video_path.exists()
            ):
                raise FileNotFoundError(
                    "video_not_found"
                )

            cap = cv2.VideoCapture(
                str(video_path)
            )

            if not cap.isOpened():
                raise RuntimeError(
                    "cv2_open_failed"
                )

            person_records = []

            try:

                for person_index, node in enumerate(
                    person_nodes,
                    start=1,
                ):

                    # Never expose historical semantic node ID
                    # such as man_1 / woman_1.
                    visual_node_id = (
                        f"visual_person_{person_index}"
                    )

                    views = split_temporal_views(
                        node.get(
                            "trajectory",
                            [],
                        )
                    )

                    segment_records = {}

                    node_has_embedding = False

                    for view_name in TEMPORAL_VIEWS:

                        encoded = encode_observations(
                            observations=views[
                                view_name
                            ],
                            cap=cap,
                            model=model,
                            preprocess=preprocess,
                            device=device,
                        )

                        if encoded is None:

                            segment_records[
                                view_name
                            ] = {
                                "status":
                                    "no_valid_visual_crop",
                                "used_frames": [],
                                "num_crops": 0,
                                "emotion_distribution": [],
                            }

                            continue

                        node_has_embedding = True

                        distribution = (
                            build_emotion_distribution(
                                image_feature=encoded[
                                    "feature"
                                ],
                                text_features=text_features,
                            )
                        )

                        segment_records[
                            view_name
                        ] = {
                            "status": "ok",
                            "used_frames":
                                encoded[
                                    "used_frames"
                                ],
                            "num_crops":
                                encoded[
                                    "num_crops"
                                ],
                            "emotion_distribution":
                                distribution,
                        }

                        view_success_counter[
                            view_name
                        ] += 1

                        view_crop_counter[
                            view_name
                        ] += encoded[
                            "num_crops"
                        ]

                        total_visual_crops += (
                            encoded[
                                "num_crops"
                            ]
                        )

                    if node_has_embedding:
                        encoded_person_nodes += 1

                    person_records.append({
                        "visual_node_id":
                            visual_node_id,

                        "trajectory_metadata": {
                            "num_observations":
                                len(
                                    clean_trajectory(
                                        node.get(
                                            "trajectory",
                                            [],
                                        )
                                    )
                                ),

                            "first_frame":
                                (
                                    node.get(
                                        "temporal_info",
                                        {}
                                    ).get(
                                        "first_frame"
                                    )
                                ),

                            "last_frame":
                                (
                                    node.get(
                                        "temporal_info",
                                        {}
                                    ).get(
                                        "last_frame"
                                    )
                                ),

                            "coverage_ratio":
                                (
                                    node.get(
                                        "temporal_info",
                                        {}
                                    ).get(
                                        "coverage_ratio"
                                    )
                                ),
                        },

                        "temporal_emotion_evidence":
                            segment_records,

                        "hard_emotion_assignment":
                            None,
                    })

            finally:
                cap.release()

            if not person_nodes:
                sample_status = (
                    "no_person_node"
                )

            elif any(
                any(
                    segment.get("status") == "ok"
                    for segment in person.get(
                        "temporal_emotion_evidence",
                        {},
                    ).values()
                )
                for person in person_records
            ):
                sample_status = "ok"

            else:
                sample_status = (
                    "no_valid_person_crop"
                )

            status_counter[
                sample_status
            ] += 1

            outputs.append({
                "schema_version":
                    SCHEMA_VERSION,

                "sample_id":
                    sample_id,

                "dataset":
                    "MER24",

                "video_path":
                    str(video_path),

                "status":
                    sample_status,

                "person_count":
                    len(person_nodes),

                "person_emotion_evidence":
                    person_records,

                "protocol": {
                    "clip_model":
                        MODEL_NAME,

                    "emotion_vocabulary_version":
                        EMOTION_VOCABULARY_VERSION,

                    "emotion_descriptors":
                        list(
                            EMOTION_DESCRIPTORS
                        ),

                    "temporal_views":
                        list(
                            TEMPORAL_VIEWS
                        ),

                    "max_crops_per_view":
                        MAX_CROPS_PER_VIEW,

                    "crop_padding_ratio":
                        CROP_PADDING_RATIO,

                    "softmax_temperature":
                        SOFTMAX_TEMPERATURE,

                    "hard_emotion_threshold":
                        None,
                },

                "scientific_integrity": {
                    "question_used":
                        False,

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

                    "historical_node_semantic_id_exposed":
                        False,

                    "hard_emotion_assignment_used":
                        False,

                    "model_trained":
                        False,

                    "clip_frozen":
                        True,

                    "threshold_tuning":
                        False,
                },
            })

        except Exception as exc:

            errors.append({
                "sample_id":
                    sample_id,
                "error":
                    str(exc),
            })

            status_counter[
                "error"
            ] += 1

            outputs.append({
                "schema_version":
                    SCHEMA_VERSION,

                "sample_id":
                    sample_id,

                "dataset":
                    "MER24",

                "status":
                    "error",

                "person_count":
                    None,

                "person_emotion_evidence":
                    [],

                "error":
                    str(exc),

                "scientific_integrity": {
                    "question_used": False,
                    "options_used": False,
                    "answer_used": False,
                    "solution_used": False,
                    "clean_list_used": False,
                    "prediction_used": False,
                    "correctness_used": False,
                },
            })

        if sample_index % 25 == 0:

            print(
                f"[{sample_index}/{EXPECTED_SAMPLES}] "
                f"person_nodes={total_person_nodes} "
                f"encoded={encoded_person_nodes} "
                f"errors={len(errors)}"
            )

    if len(outputs) != EXPECTED_SAMPLES:
        raise RuntimeError(
            "Output sample count mismatch."
        )

    summary = {
        "schema_version":
            "mer24_s04e_summary_v1",

        "expected_samples":
            EXPECTED_SAMPLES,

        "successful_output_rows":
            len(outputs),

        "error_count":
            len(errors),

        "sample_status_counts":
            dict(
                status_counter.most_common()
            ),

        "person_count_distribution": {
            str(k): v
            for k, v in sorted(
                person_count_distribution.items()
            )
        },

        "total_person_nodes":
            total_person_nodes,

        "encoded_person_nodes":
            encoded_person_nodes,

        "total_visual_crops_used":
            total_visual_crops,

        "view_success_counts":
            dict(
                view_success_counter
            ),

        "view_crop_counts":
            dict(
                view_crop_counter
            ),

        "protocol": {
            "clip_model":
                MODEL_NAME,

            "emotion_vocabulary_version":
                EMOTION_VOCABULARY_VERSION,

            "emotion_descriptors":
                list(
                    EMOTION_DESCRIPTORS
                ),

            "temporal_views":
                list(
                    TEMPORAL_VIEWS
                ),

            "max_crops_per_view":
                MAX_CROPS_PER_VIEW,

            "crop_padding_ratio":
                CROP_PADDING_RATIO,

            "softmax_temperature":
                SOFTMAX_TEMPERATURE,

            "hard_emotion_threshold":
                None,
        },

        "scientific_integrity": {
            "question_used":
                False,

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

            "model_training":
                False,

            "threshold_tuning":
                False,
        },

        "interpretation_note": (
            "CLIP scores are soft compatibility evidence between "
            "person crops and a fixed generic affective descriptor "
            "vocabulary. They are not ground-truth emotion labels."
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
    print("S04E RESULTS")
    print("=" * 100)
    print()

    print(
        "Output rows:",
        len(outputs),
    )

    print(
        "Errors:",
        len(errors),
    )

    print(
        "Sample status:",
        dict(
            status_counter.most_common()
        ),
    )

    print()

    print(
        "Person-count distribution:",
        dict(
            sorted(
                person_count_distribution.items()
            )
        ),
    )

    print(
        "Total person nodes:",
        total_person_nodes,
    )

    print(
        "Encoded person nodes:",
        encoded_person_nodes,
    )

    print(
        "Total visual crops:",
        total_visual_crops,
    )

    print()

    print(
        "View success counts:",
        dict(
            view_success_counter
        ),
    )

    print(
        "View crop counts:",
        dict(
            view_crop_counter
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
        "[PASS] S04E completed with frozen CLIP, "
        "fixed affective vocabulary, and no answer-side information."
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
