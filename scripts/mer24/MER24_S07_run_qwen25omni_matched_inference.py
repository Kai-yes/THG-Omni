#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MER24 S07
=========

Matched Qwen2.5-Omni multi-label multiple-choice inference.

Conditions
----------
baseline:
    Video + optional Audio + Original Question + Original 6 Options

generic_structured:
    baseline inputs
    + frozen MER24 S06-v1 generic VISUAL structured evidence

emotion_structured:
    baseline inputs
    + frozen MER24 S06-v2 emotion-aware VISUAL structured evidence

Matched-control rule
--------------------
All three conditions use exactly the same:
- 150 MER24 samples
- video
- audio
- question
- six answer options
- Qwen2.5-Omni model
- processor
- video sampling
- system prompt
- decoding
- multi-label answer parser

Only the auxiliary visual evidence differs.

Scientific-integrity rule
-------------------------
S07 copies ONLY inference-safe fields from the MER24 sample list.

S07 does NOT retain or use:
- answer
- final_answer
- solution
- clean_list
- correctness
- any prior QA prediction

Ground-truth scoring is deferred to S08.

IMPORTANT
---------
Neither S06-v1 nor S06-v2 "structured_evidence_text" is passed directly
to Qwen, because those strings contain question-side semantic
reformulations.

Instead, S07 serializes ONLY the frozen visual evidence structures.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import re
import json
import argparse
from pathlib import Path

import av
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

from transformers import (
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen2_5OmniProcessor,
)

from qwen_omni_utils import process_mm_info


# =============================================================================
# FIXED PROTOCOL
# =============================================================================

ROOT = _thg.ROOT

VIDEO_ROOT = _thg.INTENT / 'videos'

DEFAULT_MODEL_PATH = (
    str(_thg.OMNI)
)

DEFAULT_QA_PATH = (
    ROOT
    / "outputs/sample_lists/MER24_samples.json"
)

DEFAULT_GENERIC_S06_PATH = (
    ROOT
    / "outputs/mer24/s06_structured_evidence/"
      "mer24_s06_structured_evidence.jsonl"
)

DEFAULT_EMOTION_S06_PATH = (
    ROOT
    / "outputs/mer24/s06_v2_emotion_aware_structured_evidence/"
      "mer24_s06_v2_emotion_aware_structured_evidence.jsonl"
)

EXPECTED_SAMPLES = 150

VIDEO_FPS = 0.25
VIDEO_MIN_PIXELS = 28 * 28
VIDEO_MAX_PIXELS = 196 * 196

DEFAULT_MAX_NEW_TOKENS = 32

OPTION_LABELS = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
)

VALID_CONDITIONS = {
    "baseline",
    "generic_structured",
    "emotion_structured",
}


# =============================================================================
# SAME SYSTEM PROMPT FOR ALL CONDITIONS
# =============================================================================

SYSTEM_PROMPT = """
You are a video understanding assistant.

Analyze the provided video and audio carefully and answer the
multiple-choice question.

One or more options may be correct.

Auxiliary structured visual evidence may also be provided. If present,
treat it only as uncertain supporting evidence and rely on the original
video and audio when the evidence is ambiguous.

Return only the selected option letter or letters from A to F.
If multiple options are selected, separate them with commas.
Do not provide explanations.
""".strip()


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


def load_jsonl(path):

    rows = []

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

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
                    f"Invalid JSONL line {line_no} "
                    f"in {path}: {exc}"
                )

    return rows


def atomic_save_json(
    path,
    obj,
):

    path = Path(path)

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


def index_by_sample_id(
    rows,
    name,
):

    result = {}

    for row in rows:

        sid = row.get(
            "sample_id"
        )

        if not sid:

            raise RuntimeError(
                f"{name}: row missing sample_id."
            )

        if sid in result:

            raise RuntimeError(
                f"{name}: duplicate sample_id {sid}"
            )

        result[
            sid
        ] = row

    return result


# =============================================================================
# AUDIO
# =============================================================================

def check_video_has_audio(
    video_path,
):

    try:

        container = av.open(
            video_path
        )

        try:

            return any(
                stream.type == "audio"
                for stream in container.streams
            )

        finally:

            container.close()

    except Exception:

        return False


# =============================================================================
# MULTI-LABEL OPTION PARSER
# =============================================================================

def normalize_option_set(
    letters,
):

    valid = {
        x
        for x in letters
        if x in OPTION_LABELS
    }

    return [
        label
        for label in OPTION_LABELS
        if label in valid
    ]


def extract_option_set(
    text,
):
    """
    Conservative parser.

    Examples:
        B
        B,C
        C, D
        A C E F
        Answer: B, D
        Options B and D

    Returns:
        ["B", "D"]

    or None when parsing is not sufficiently reliable.
    """

    text = str(
        text or ""
    ).strip()

    if not text:
        return None

    upper = text.upper()

    # -------------------------------------------------------------------------
    # 0. First non-empty line
    #
    # The generation protocol asks for option letters only.
    # Qwen2.5-Omni may append role-like artifacts such as "Human"
    # after a valid first-line answer. Therefore the first non-empty
    # line is parsed first.
    #
    # Accepted examples:
    #   C
    #   B,D
    #   B, D
    #   A and C
    #   A,C,E,F
    #
    # Natural-language lines are deliberately rejected.
    # This rule is GT-independent.
    # -------------------------------------------------------------------------

    first_line = next(
        (
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ),
        "",
    )

    if first_line:

        first_upper = first_line.upper()

        # Remove harmless trailing punctuation.
        first_upper = re.sub(
            r"[\.\)\:]\s*$",
            "",
            first_upper,
        ).strip()

        # Extract isolated option letters only.
        first_letters = re.findall(
            r"(?<![A-Z])([A-F])(?![A-Z])",
            first_upper,
        )

        if first_letters:

            # Verify that everything apart from the option letters consists
            # only of allowed separators. This prevents accepting prose such
            # as "Because C is correct".
            residue = re.sub(
                r"(?<![A-Z])[A-F](?![A-Z])",
                "",
                first_upper,
            )

            residue = re.sub(
                r"\bAND\b",
                "",
                residue,
            )

            residue = re.sub(
                r"[\s,;/&+]+",
                "",
                residue,
            )

            if residue == "":

                normalized = normalize_option_set(
                    first_letters
                )

                if normalized:
                    return normalized

    # -------------------------------------------------------------------------
    # 1. Exact clean option-set output
    # -------------------------------------------------------------------------

    exact = re.fullmatch(
        r"\s*"
        r"([A-F])"
        r"(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)"
        r"([A-F])"
        r"(?:"
            r"(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)"
            r"([A-F])"
        r")?"
        r"(?:"
            r"(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)"
            r"([A-F])"
        r")?"
        r"(?:"
            r"(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)"
            r"([A-F])"
        r")?"
        r"(?:"
            r"(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)"
            r"([A-F])"
        r")?"
        r"\s*[\.\)]?\s*",
        upper,
    )

    if exact:

        letters = [
            group
            for group in exact.groups()
            if group
        ]

        normalized = normalize_option_set(
            letters
        )

        return normalized or None

    # Single exact option.
    single = re.fullmatch(
        r"\s*([A-F])[\.\)\:\s]*",
        upper,
    )

    if single:

        return [
            single.group(1)
        ]

    # -------------------------------------------------------------------------
    # 2. Explicit answer phrases
    # -------------------------------------------------------------------------

    patterns = [
        r"(?:FINAL\s+ANSWER|ANSWER|ANSWERS|SELECTED\s+OPTIONS?|OPTIONS?)"
        r"\s*(?:IS|ARE|:)?\s*"
        r"([A-F](?:\s*(?:,|;|/|&|\+|AND|\s)\s*[A-F]){0,5})",

        r"(?:I\s+SELECT|I\s+CHOOSE|SELECT|CHOOSE)\s+"
        r"([A-F](?:\s*(?:,|;|/|&|\+|AND|\s)\s*[A-F]){0,5})",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            upper,
        )

        if not match:
            continue

        candidate = match.group(1)

        letters = re.findall(
            r"(?<![A-Z])([A-F])(?![A-Z])",
            candidate,
        )

        normalized = normalize_option_set(
            letters
        )

        if normalized:
            return normalized

    # -------------------------------------------------------------------------
    # 3. Conservative fallback
    #
    # Only use isolated A-F letters when no unrelated alphabetic prose
    # creates ambiguity.
    # -------------------------------------------------------------------------

    letters = re.findall(
        r"(?<![A-Z])([A-F])(?![A-Z])",
        upper,
    )

    normalized = normalize_option_set(
        letters
    )

    if not normalized:
        return None

    # Avoid parsing arbitrary verbose prose merely because it contains
    # isolated letters.
    cleaned = re.sub(
        r"(?<![A-Z])[A-F](?![A-Z])",
        "",
        upper,
    )

    cleaned = re.sub(
        r"[\s,\.;:/&+\-\(\)\[\]]+",
        "",
        cleaned,
    )

    allowed_words = {
        "",
        "ANSWER",
        "ANSWERS",
        "FINALANSWER",
        "OPTION",
        "OPTIONS",
        "SELECT",
        "SELECTED",
        "AND",
    }

    if cleaned in allowed_words:
        return normalized

    return None


def option_set_to_string(
    prediction,
):

    if not prediction:
        return None

    return ",".join(
        prediction
    )


# =============================================================================
# OPTIONS
# =============================================================================

def format_options(
    options,
):

    if not isinstance(
        options,
        list,
    ):

        raise RuntimeError(
            "options must be a list."
        )

    if len(options) != 6:

        raise RuntimeError(
            f"Expected six options, found {len(options)}."
        )

    result = []

    for label, option in zip(
        OPTION_LABELS,
        options,
    ):

        text = str(
            option
        ).strip()

        # Remove a source-side A-F prefix if already present.
        text = re.sub(
            r"^\s*[A-F]\s*[\.\)\:\-]\s*",
            "",
            text,
            flags=re.I,
        )

        result.append(
            f"{label}. {text}"
        )

    return "\n".join(
        result
    )


# =============================================================================
# BASIC FORMAT
# =============================================================================

def fmt(
    value,
    digits=3,
):

    if value is None:
        return "unknown"

    try:

        return (
            f"{float(value):.{digits}f}"
        )

    except Exception:

        return "unknown"


# =============================================================================
# GENERIC S06-v1 VISUAL FORMATTER
# =============================================================================

def build_generic_visual_evidence_text(
    s06,
):
    """
    IMPORTANT:
    Does NOT use:
    - requested_semantics
    - query_structure
    - structured_evidence_text

    Only frozen visual evidence structures are serialized.
    """

    lines = []

    lines.append(
        "Auxiliary Structured Visual Evidence:"
    )

    # -------------------------------------------------------------------------
    # Referent grounding
    # -------------------------------------------------------------------------

    groundings = s06.get(
        "referent_grounding",
        [],
    )

    if groundings:

        lines.append(
            "- Visual referent grounding "
            "(weights represent uncertainty):"
        )

        for item in groundings:

            description = (
                item.get(
                    "canonical_description"
                )
                or item.get(
                    "referent_id"
                )
                or "referent"
            )

            distribution = item.get(
                "visual_node_distribution",
                [],
            )

            basis = item.get(
                "grounding_basis",
                "unknown",
            )

            if not distribution:

                lines.append(
                    f"  * {description}: unresolved."
                )

                continue

            rendered = []

            for candidate in distribution:

                node_id = candidate.get(
                    "visual_node_id"
                )

                weight = candidate.get(
                    "weight"
                )

                if node_id:

                    rendered.append(
                        f"{node_id}={fmt(weight)}"
                    )

            if rendered:

                lines.append(
                    f"  * {description}: "
                    + ", ".join(rendered)
                    + f"; basis={basis}."
                )

            else:

                lines.append(
                    f"  * {description}: unresolved."
                )

    else:

        lines.append(
            "- No explicit visual referent grounding is available."
        )

    # -------------------------------------------------------------------------
    # Referent-pair temporal geometry
    # -------------------------------------------------------------------------

    valid_pairs = [

        pair

        for pair in s06.get(
            "referent_pair_geometry",
            [],
        )

        if pair.get(
            "status"
        ) == "ok"
    ]

    if valid_pairs:

        lines.append(
            "- Temporal person-pair geometry:"
        )

        for pair in valid_pairs:

            a = (
                pair.get(
                    "description_a"
                )
                or pair.get(
                    "referent_a"
                )
                or "first referent"
            )

            b = (
                pair.get(
                    "description_b"
                )
                or pair.get(
                    "referent_b"
                )
                or "second referent"
            )

            g = pair.get(
                "aggregated_geometry",
                {},
            )

            lines.append(
                f"  * {a} <-> {b}: "
                f"co-visible="
                f"{fmt(g.get('expected_co_visible_ratio'))}; "
                f"median normalized distance="
                f"{fmt(g.get('expected_median_normalized_distance'))}; "
                f"late-minus-early distance="
                f"{fmt(g.get('expected_late_minus_early_distance'))}; "
                f"mean bbox IoU="
                f"{fmt(g.get('expected_mean_bbox_iou'))}; "
                f"P(first left of second)="
                f"{fmt(g.get('probability_first_left_of_second'))}; "
                f"P(first above second)="
                f"{fmt(g.get('probability_first_above_second'))}; "
                f"same-node ambiguity mass="
                f"{fmt(pair.get('same_node_probability_mass'))}."
            )

    else:

        lines.append(
            "- No reliable referent-pair temporal geometry is available."
        )

    lines.append(
        "- These geometric measurements do not by themselves establish "
        "speech, emotion, intention, attitude, or social relationship."
    )

    return "\n".join(
        lines
    )


# =============================================================================
# EMOTION-AWARE S06-v2 VISUAL FORMATTER
# =============================================================================

def render_affective_descriptors(
    descriptors,
):

    if not descriptors:
        return "unavailable"

    rendered = []

    for item in descriptors:

        descriptor = str(
            item.get(
                "descriptor",
                "unknown",
            )
        )

        similarity = item.get(
            "clip_cosine_similarity"
        )

        weight = item.get(
            "soft_weight"
        )

        rendered.append(
            f"{descriptor}"
            f"(sim={fmt(similarity)}, "
            f"weight={fmt(weight)})"
        )

    return ", ".join(
        rendered
    )


def build_emotion_visual_evidence_text(
    s06,
):
    """
    Serialize ONLY the visual portions of S06-v2.

    Explicitly excludes:
    - requested_semantics
    - query_structure
    - structured_evidence_text
    """

    lines = []

    lines.append(
        "Auxiliary Emotion-Aware Structured Visual Evidence "
        "(uncertainty preserved):"
    )

    # -------------------------------------------------------------------------
    # Referent grounding
    # -------------------------------------------------------------------------

    groundings = s06.get(
        "referent_grounding",
        [],
    )

    if groundings:

        lines.append(
            "- Visual referent grounding "
            "(weights represent uncertainty):"
        )

        for item in groundings:

            description = (
                item.get(
                    "canonical_description"
                )
                or item.get(
                    "referent_id"
                )
                or "referent"
            )

            distribution = item.get(
                "visual_node_distribution",
                [],
            )

            basis = item.get(
                "grounding_basis",
                "unknown",
            )

            if not distribution:

                lines.append(
                    f"  * {description}: unresolved."
                )

                continue

            rendered = []

            for candidate in distribution:

                node_id = candidate.get(
                    "visual_node_id"
                )

                weight = candidate.get(
                    "weight"
                )

                if node_id:

                    rendered.append(
                        f"{node_id}={fmt(weight)}"
                    )

            if rendered:

                lines.append(
                    f"  * {description}: "
                    + ", ".join(rendered)
                    + f"; basis={basis}."
                )

            else:

                lines.append(
                    f"  * {description}: unresolved."
                )

    else:

        lines.append(
            "- No explicit visual referent grounding is available."
        )

    # -------------------------------------------------------------------------
    # Temporal affective evidence
    # -------------------------------------------------------------------------

    affective_nodes = s06.get(
        "temporal_affective_nodes",
        [],
    )

    if affective_nodes:

        lines.append(
            "- Temporal person-level affective visual evidence:"
        )

        for person in affective_nodes:

            node_id = person.get(
                "visual_node_id"
            )

            if not node_id:
                continue

            lines.append(
                f"  * {node_id}:"
            )

            temporal = person.get(
                "temporal_affective_evidence",
                {},
            )

            for view_name in (
                "early",
                "middle",
                "late",
                "global",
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

                descriptors = view.get(
                    "top_descriptors",
                    [],
                )

                lines.append(
                    f"      {view_name}: "
                    f"{render_affective_descriptors(descriptors)}."
                )

    else:

        lines.append(
            "- No person-level affective visual evidence is available."
        )

    # -------------------------------------------------------------------------
    # All measurable neutral person-pair geometry
    # -------------------------------------------------------------------------

    pairs = s06.get(
        "person_pair_geometry",
        [],
    )

    if pairs:

        lines.append(
            "- Measured person-pair visual geometry:"
        )

        for pair in pairs:

            a = pair.get(
                "visual_node_a",
                "first person",
            )

            b = pair.get(
                "visual_node_b",
                "second person",
            )

            lines.append(
                f"  * {a} <-> {b}: "
                f"co-visible="
                f"{fmt(pair.get('co_visible_ratio'))}; "
                f"median normalized distance="
                f"{fmt(pair.get('median_normalized_center_distance'))}; "
                f"late-minus-early distance="
                f"{fmt(pair.get('late_minus_early_distance'))}; "
                f"mean bbox IoU="
                f"{fmt(pair.get('mean_bbox_iou'))}; "
                f"P(first left of second)="
                f"{fmt(pair.get('a_left_of_b_fraction'))}; "
                f"P(first above second)="
                f"{fmt(pair.get('a_above_b_fraction'))}."
            )

    else:

        lines.append(
            "- No measurable person-pair geometry is available."
        )

    lines.append(
        "- CLIP affective descriptors are soft visual compatibility "
        "evidence, not verified emotion labels."
    )

    lines.append(
        "- Geometric proximity and co-visibility do not by themselves "
        "establish speech, emotion, intention, attitude, or "
        "social relationship."
    )

    return "\n".join(
        lines
    )


# =============================================================================
# VIDEO PATH RESOLUTION
# =============================================================================

def resolve_original_video_path(
    item,
):
    """
    Resolve only inference-safe video/path fields.

    No GT field is inspected.
    """

    candidates_raw = []

    for key in (
        "video_path",
        "path",
        "video",
    ):

        value = item.get(
            key
        )

        if value:

            candidates_raw.append(
                str(value)
            )

    candidates = []

    for value in candidates_raw:

        path = Path(value)

        # Absolute path.
        candidates.append(
            path
        )

        # Relative to the shared video root.
        candidates.append(
            VIDEO_ROOT / value
        )

        # Some sample lists store:
        # MER24/sample_xxxxxxxx.mp4
        if not str(value).startswith(
            "MER24/"
        ):

            candidates.append(
                VIDEO_ROOT
                / "MER24"
                / Path(value).name
            )

    seen = set()

    for path in candidates:

        key = str(path)

        if key in seen:
            continue

        seen.add(key)

        if path.exists():
            return path

    return None


# =============================================================================
# DATASET
# =============================================================================

class MER24MatchedDataset(
    Dataset
):

    def __init__(
        self,
        qa_path,
        generic_s06_path,
        emotion_s06_path,
        condition,
        max_samples=None,
    ):

        self.condition = condition

        # ---------------------------------------------------------------------
        # Original MER24 sample list
        # -------------------------------------------------------------------------

        raw_samples = load_json(
            qa_path
        )

        if not isinstance(
            raw_samples,
            list,
        ):

            raise RuntimeError(
                "MER24_samples.json must be a JSON list."
            )

        if len(
            raw_samples
        ) != EXPECTED_SAMPLES:

            raise RuntimeError(
                f"Expected {EXPECTED_SAMPLES} MER24 samples; "
                f"found {len(raw_samples)}."
            )

        # ---------------------------------------------------------------------
        # CRITICAL SANITIZATION
        #
        # Only inference-safe fields are copied.
        #
        # GT-bearing fields such as:
        # answer / final_answer / solution / clean_list / raw
        # are never copied into self.data.
        # -------------------------------------------------------------------------

        sanitized = []

        for item in raw_samples:

            sid = item.get(
                "sample_id"
            )

            problem = item.get(
                "problem"
            )

            options = item.get(
                "options"
            )

            if not sid:

                raise RuntimeError(
                    "MER24 sample missing sample_id."
                )

            if not problem:

                raise RuntimeError(
                    f"MER24 sample missing problem: {sid}"
                )

            if not isinstance(
                options,
                list,
            ) or len(options) != 6:

                raise RuntimeError(
                    f"MER24 sample has invalid options: {sid}"
                )

            video_path = (
                resolve_original_video_path(
                    item
                )
            )

            if video_path is None:

                raise RuntimeError(
                    f"Cannot resolve video path: {sid}"
                )

            sanitized.append({
                "sample_id":
                    str(sid),

                "question":
                    str(problem).strip(),

                "options":
                    list(options),

                "video_path":
                    str(video_path),
            })

        # ---------------------------------------------------------------------
        # Unique IDs
        # -------------------------------------------------------------------------

        ids = [
            row[
                "sample_id"
            ]
            for row in sanitized
        ]

        if len(set(ids)) != EXPECTED_SAMPLES:

            raise RuntimeError(
                "MER24 sample IDs are not unique."
            )

        qa_ids = set(
            ids
        )

        # ---------------------------------------------------------------------
        # Frozen S06-v1
        # -------------------------------------------------------------------------

        generic_rows = load_jsonl(
            generic_s06_path
        )

        if len(
            generic_rows
        ) != EXPECTED_SAMPLES:

            raise RuntimeError(
                f"Generic S06 expected {EXPECTED_SAMPLES}, "
                f"found {len(generic_rows)}."
            )

        self.generic_s06 = (
            index_by_sample_id(
                generic_rows,
                "Generic S06",
            )
        )

        # ---------------------------------------------------------------------
        # Frozen S06-v2
        # -------------------------------------------------------------------------

        emotion_rows = load_jsonl(
            emotion_s06_path
        )

        if len(
            emotion_rows
        ) != EXPECTED_SAMPLES:

            raise RuntimeError(
                f"Emotion S06 expected {EXPECTED_SAMPLES}, "
                f"found {len(emotion_rows)}."
            )

        self.emotion_s06 = (
            index_by_sample_id(
                emotion_rows,
                "Emotion S06",
            )
        )

        if (
            set(
                self.generic_s06.keys()
            )
            != qa_ids
        ):

            raise RuntimeError(
                "MER24 QA IDs and generic S06 IDs do not match."
            )

        if (
            set(
                self.emotion_s06.keys()
            )
            != qa_ids
        ):

            raise RuntimeError(
                "MER24 QA IDs and emotion S06 IDs do not match."
            )

        # ---------------------------------------------------------------------
        # Optional engineering smoke test
        # -------------------------------------------------------------------------

        if max_samples is not None:

            if max_samples <= 0:

                raise RuntimeError(
                    "--max_samples must be > 0."
                )

            sanitized = sanitized[
                :max_samples
            ]

        self.data = sanitized

        print("=" * 90)
        print("MER24 S07 DATASET VALIDATION")
        print("=" * 90)

        print(
            "Condition              :",
            condition,
        )

        print(
            "Loaded samples         :",
            len(
                self.data
            ),
        )

        print(
            "Original total         :",
            EXPECTED_SAMPLES,
        )

        print(
            "Options / sample       :",
            6,
        )

        print(
            "GT fields retained     : NO"
        )

        print(
            "Solution retained      : NO"
        )

        print(
            "Generic S06 ID match   : PASS"
        )

        print(
            "Emotion S06 ID match   : PASS"
        )

        print("=" * 90)

    def __len__(
        self,
    ):

        return len(
            self.data
        )

    def build_user_text(
        self,
        item,
    ):

        text = (
            "Question:\n"
            f"{item['question']}\n\n"
            "Options:\n"
            f"{format_options(item['options'])}"
        )

        # ---------------------------------------------------------------------
        # ONLY EXPERIMENTAL DIFFERENCE
        # -------------------------------------------------------------------------

        if (
            self.condition
            == "generic_structured"
        ):

            evidence = (
                build_generic_visual_evidence_text(
                    self.generic_s06[
                        item[
                            "sample_id"
                        ]
                    ]
                )
            )

            text += (
                "\n\n"
                + evidence
            )

        elif (
            self.condition
            == "emotion_structured"
        ):

            evidence = (
                build_emotion_visual_evidence_text(
                    self.emotion_s06[
                        item[
                            "sample_id"
                        ]
                    ]
                )
            )

            text += (
                "\n\n"
                + evidence
            )

        text += (
            "\n\n"
            "Select all correct options. "
            "Return only the selected option letter or letters "
            "from A to F. "
            "If multiple options are correct, separate them with commas. "
            "Do not provide explanations."
        )

        return text

    def __getitem__(
        self,
        index,
    ):

        item = self.data[
            index
        ]

        video_path = Path(
            item[
                "video_path"
            ]
        )

        if not video_path.exists():

            raise FileNotFoundError(
                str(video_path)
            )

        content = [
            {
                "type":
                    "video",

                "video":
                    str(
                        video_path
                    ),

                "fps":
                    VIDEO_FPS,

                "min_pixels":
                    VIDEO_MIN_PIXELS,

                "max_pixels":
                    VIDEO_MAX_PIXELS,
            }
        ]

        has_audio = (
            check_video_has_audio(
                str(
                    video_path
                )
            )
        )

        if has_audio:

            content.append({
                "type":
                    "audio",

                "audio":
                    str(
                        video_path
                    ),
            })

        content.append({
            "type":
                "text",

            "text":
                self.build_user_text(
                    item
                ),
        })

        message = [
            {
                "role":
                    "system",

                "content": [
                    {
                        "type":
                            "text",

                        "text":
                            SYSTEM_PROMPT,
                    }
                ],
            },

            {
                "role":
                    "user",

                "content":
                    content,
            },
        ]

        audios, images, videos = (
            process_mm_info(
                message,
                use_audio_in_video=False,
            )
        )

        return {
            "id":
                item[
                    "sample_id"
                ],

            "message":
                message,

            "images":
                images,

            "videos":
                videos,

            "audios":
                audios,

            "has_audio":
                has_audio,

            "video_path":
                str(
                    video_path
                ),
        }


# =============================================================================
# COLLATE
# =============================================================================

def collate_fn(
    batch
):

    return batch


# =============================================================================
# MAIN
# =============================================================================

def main(
    args
):

    if args.condition not in VALID_CONDITIONS:

        raise RuntimeError(
            "Invalid condition."
        )

    print("=" * 100)

    print(
        "MER24 S07 - Matched Qwen2.5-Omni Multi-Label Inference"
    )

    print("=" * 100)
    print()

    print(
        "Condition               :",
        args.condition,
    )

    print(
        "Model                   :",
        args.model_path,
    )

    print(
        "Video FPS               :",
        VIDEO_FPS,
    )

    print(
        "Video min pixels        :",
        VIDEO_MIN_PIXELS,
    )

    print(
        "Video max pixels        :",
        VIDEO_MAX_PIXELS,
    )

    print(
        "Max new tokens          :",
        args.max_new_tokens,
    )

    print(
        "Generic visual evidence :",
        args.condition
        == "generic_structured",
    )

    print(
        "Emotion visual evidence :",
        args.condition
        == "emotion_structured",
    )

    print(
        "Question semantics cues : NO"
    )

    print(
        "GT / solution read      : NO"
    )

    print(
        "Accuracy computed        : NO"
    )

    print()

    # =========================================================================
    # MODEL
    # =========================================================================

    print(
        "Loading Qwen2.5-Omni Thinker..."
    )

    model = (
        Qwen2_5OmniThinkerForConditionalGeneration
        .from_pretrained(

            args.model_path,

            torch_dtype=
                torch.bfloat16,

            device_map=
                "cuda",

            attn_implementation=
                "sdpa",
        )
    )

    model.eval()

    processor = (
        Qwen2_5OmniProcessor
        .from_pretrained(
            args.model_path
        )
    )

    print(
        "[OK] Model loaded."
    )

    # =========================================================================
    # DATASET
    # =========================================================================

    dataset = (
        MER24MatchedDataset(

            qa_path=
                args.data_path,

            generic_s06_path=
                args.generic_s06_path,

            emotion_s06_path=
                args.emotion_s06_path,

            condition=
                args.condition,

            max_samples=
                args.max_samples,
        )
    )

    loader = DataLoader(

        dataset,

        batch_size=1,

        shuffle=False,

        num_workers=0,

        collate_fn=
            collate_fn,
    )

    output_path = Path(
        args.output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =========================================================================
    # RESUME
    # =========================================================================

    if output_path.exists():

        old = load_json(
            output_path
        )

        if not isinstance(
            old,
            list,
        ):

            raise RuntimeError(
                "Existing output must be a JSON list."
            )

        for row in old:

            if (
                row.get(
                    "condition"
                )
                != args.condition
            ):

                raise RuntimeError(
                    "Existing output contains another condition."
                )

        results = old

        finished = {
            row[
                "id"
            ]
            for row in results
            if row.get(
                "id"
            )
        }

        print(
            "Resume:",
            len(
                finished
            ),
        )

    else:

        results = []

        finished = set()

    # =========================================================================
    # INFERENCE
    # =========================================================================

    for batch in tqdm(
        loader,
        total=len(loader),
    ):

        for sample in batch:

            sid = sample[
                "id"
            ]

            if sid in finished:
                continue

            text = (
                processor
                .apply_chat_template(

                    [
                        sample[
                            "message"
                        ]
                    ],

                    tokenize=False,

                    add_generation_prompt=True,
                )
            )

            inputs = processor(

                text=text,

                audio=
                    sample[
                        "audios"
                    ],

                images=
                    sample[
                        "images"
                    ],

                videos=
                    sample[
                        "videos"
                    ],

                return_tensors=
                    "pt",

                padding=
                    True,

                use_audio_in_video=
                    False,
            )

            inputs = (
                inputs
                .to(
                    model.device
                )
                .to(
                    model.dtype
                )
            )

            with torch.inference_mode():

                output_ids = (
                    model.generate(

                        **inputs,

                        max_new_tokens=
                            args.max_new_tokens,
                    )
                )

            generated_ids = (
                output_ids[
                    0,
                    inputs.input_ids.shape[1]:
                ]
            )

            output_text = (
                processor.decode(

                    generated_ids,

                    skip_special_tokens=True,
                )
                .strip()
            )

            prediction_set = (
                extract_option_set(
                    output_text
                )
            )

            prediction = (
                option_set_to_string(
                    prediction_set
                )
            )

            result = {

                "id":
                    sid,

                "condition":
                    args.condition,

                "prediction":
                    prediction,

                "prediction_set":
                    prediction_set,

                "raw_output":
                    output_text,

                "has_audio":
                    sample[
                        "has_audio"
                    ],

                "protocol": {

                    "model_class":
                        "Qwen2_5OmniThinkerForConditionalGeneration",

                    "model_path":
                        args.model_path,

                    "video_fps":
                        VIDEO_FPS,

                    "video_min_pixels":
                        VIDEO_MIN_PIXELS,

                    "video_max_pixels":
                        VIDEO_MAX_PIXELS,

                    "max_new_tokens":
                        args.max_new_tokens,

                    "use_audio_in_video":
                        False,

                    "condition":
                        args.condition,

                    "multi_label":
                        True,

                    "option_labels":
                        list(
                            OPTION_LABELS
                        ),

                    "gt_available_to_inference":
                        False,

                    "question_semantics_reformulation_used":
                        False,
                },
            }

            results.append(
                result
            )

            finished.add(
                sid
            )

            atomic_save_json(
                output_path,
                results,
            )

    # =========================================================================
    # REPORT
    # =========================================================================

    parsed = sum(
        isinstance(
            row.get(
                "prediction_set"
            ),
            list,
        )
        and len(
            row.get(
                "prediction_set"
            )
        ) >= 1

        for row in results
    )

    single_label_predictions = sum(
        isinstance(
            row.get(
                "prediction_set"
            ),
            list,
        )
        and len(
            row.get(
                "prediction_set"
            )
        ) == 1

        for row in results
    )

    multi_label_predictions = sum(
        isinstance(
            row.get(
                "prediction_set"
            ),
            list,
        )
        and len(
            row.get(
                "prediction_set"
            )
        ) >= 2

        for row in results
    )

    print()
    print("=" * 100)

    print(
        "S07 CONDITION FINISHED"
    )

    print("=" * 100)

    print(
        "Condition          :",
        args.condition,
    )

    print(
        "Results            :",
        len(
            results
        ),
    )

    print(
        "Parsed answers     :",
        parsed,
    )

    print(
        "Unparsed answers   :",
        len(
            results
        )
        -
        parsed,
    )

    print(
        "Single-label preds :",
        single_label_predictions,
    )

    print(
        "Multi-label preds  :",
        multi_label_predictions,
    )

    print(
        "Output             :",
        output_path,
    )

    print(
        "GT used            : NO"
    )

    print(
        "Accuracy scored    : NO"
    )

    if (
        args.max_samples
        is None
        and
        len(results)
        == EXPECTED_SAMPLES
    ):

        print(
            "[PASS] Full frozen-condition inference completed."
        )

    elif (
        args.max_samples
        is not None
        and
        len(results)
        == args.max_samples
    ):

        print(
            "[PASS] Engineering smoke test completed."
        )

        print(
            "[NOTE] Smoke-test outputs must not be used "
            "for accuracy reporting."
        )

    else:

        print(
            "[WARN] Requested inference set is not complete."
        )

    print("=" * 100)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=[
            "baseline",
            "generic_structured",
            "emotion_structured",
        ],
    )

    parser.add_argument(
        "--model_path",
        default=
            DEFAULT_MODEL_PATH,
    )

    parser.add_argument(
        "--data_path",
        default=
            str(
                DEFAULT_QA_PATH
            ),
    )

    parser.add_argument(
        "--generic_s06_path",
        default=
            str(
                DEFAULT_GENERIC_S06_PATH
            ),
    )

    parser.add_argument(
        "--emotion_s06_path",
        default=
            str(
                DEFAULT_EMOTION_S06_PATH
            ),
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=
            DEFAULT_MAX_NEW_TOKENS,
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,

        help=(
            "Engineering smoke test only. "
            "Never score limited-run outputs."
        ),
    )

    parser.add_argument(
        "--output_path",
        required=True,
    )

    args = parser.parse_args()

    main(
        args
    )
