#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Social-IQ S07-v2
================

Matched Qwen2.5-Omni inference.

A / baseline:
    Video + optional Audio + Original Question + Original Options

S / structured:
    Video + optional Audio + Original Question + Original Options
    + frozen S06 VISUAL structured evidence

Matched-control rule
--------------------
Both conditions use exactly the same:
- original 2737 Social-IQ samples
- video
- audio
- question
- options
- model
- processor
- video sampling
- system prompt
- decoding
- answer parser

The only intended difference is the presence/absence of frozen S06
VISUAL structured evidence.

IMPORTANT
---------
S07 does NOT read:
- answer
- final_answer
- solution
- raw solution
- correctness
- baseline predictions

Ground-truth scoring is deferred to S08.

Dataset status
--------------
These 2737 samples have been exposed during S02-S06 development.
Therefore S07 is a development-set evaluation, not an untouched final test.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import os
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

DEFAULT_MODEL_PATH = (
    str(_thg.OMNI)
)

DEFAULT_QA_PATH = (
    ROOT
    / "outputs/sample_lists/social_iq_samples.json"
)

DEFAULT_S06_PATH = (
    ROOT
    / "outputs/social_iq/s06_structured_evidence/"
      "social_iq_s06_structured_evidence.jsonl"
)

DEFAULT_OUTPUT_DIR = (
    ROOT
    / "outputs/social_iq/s07_qwen25omni"
)

EXPECTED_SAMPLES = 2737

VIDEO_FPS = 0.25
VIDEO_MIN_PIXELS = 28 * 28
VIDEO_MAX_PIXELS = 196 * 196

DEFAULT_MAX_NEW_TOKENS = 32


# =============================================================================
# SAME SYSTEM PROMPT FOR BOTH CONDITIONS
# =============================================================================

SYSTEM_PROMPT = """
You are a video understanding assistant.

Analyze the provided video and audio carefully and answer the
multiple-choice question.

Auxiliary structured visual evidence may also be provided. If present,
treat it only as uncertain supporting evidence and rely on the original
video and audio when the evidence is ambiguous.

Return only one final option letter: A, B, C, or D.
""".strip()


# =============================================================================
# IO
# =============================================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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
                    f"Invalid JSONL line {line_no} in {path}: {exc}"
                )

    return rows


def atomic_save_json(path, obj):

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


# =============================================================================
# AUDIO
# =============================================================================

def check_video_has_audio(video_path):

    try:

        container = av.open(
            video_path
        )

        try:

            has_audio = any(
                stream.type == "audio"
                for stream
                in container.streams
            )

        finally:

            container.close()

        return has_audio

    except Exception:

        return False


# =============================================================================
# ANSWER PARSER
# =============================================================================

def extract_option_letter(text):

    text = str(
        text or ""
    ).strip()

    if not text:
        return None

    # -------------------------------------------------------------------------
    # Exact output
    # -------------------------------------------------------------------------

    match = re.fullmatch(
        r"\s*([ABCD])[\.\)\:\s]*",
        text,
        flags=re.I,
    )

    if match:
        return (
            match.group(1)
            .upper()
        )

    # -------------------------------------------------------------------------
    # Common verbose formats
    # -------------------------------------------------------------------------

    patterns = [

        r"\banswer\s*(?:is|:)?\s*([ABCD])\b",

        r"\boption\s*([ABCD])\b",

        r"^\s*([ABCD])[\.\)]\s+",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.I,
        )

        if match:

            return (
                match.group(1)
                .upper()
            )

    # -------------------------------------------------------------------------
    # Conservative fallback
    # -------------------------------------------------------------------------

    letters = re.findall(
        r"(?<![A-Za-z])([ABCD])(?![A-Za-z])",
        text.upper(),
    )

    unique = sorted(
        set(
            letters
        )
    )

    if len(unique) == 1:
        return unique[0]

    return None


# =============================================================================
# OPTIONS
# =============================================================================

def format_options(options):

    if not isinstance(
        options,
        list,
    ):

        raise RuntimeError(
            "options must be a list"
        )

    if len(options) != 4:

        raise RuntimeError(
            f"Expected four options, found {len(options)}"
        )

    labels = [
        "A",
        "B",
        "C",
        "D",
    ]

    result = []

    for label, option in zip(
        labels,
        options,
    ):

        text = str(
            option
        ).strip()

        # Source Social-IQ already uses strings such as:
        # "A. ..."
        #
        # Remove the existing prefix, then write one fixed format.
        text = re.sub(
            r"^\s*[ABCD]\s*[\.\)\:\-]\s*",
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
# S06 VISUAL-EVIDENCE FORMATTER
# =============================================================================
#
# IMPORTANT:
#
# We intentionally DO NOT include S06 "requested_semantics".
#
# Those cues are deterministic reformulations of the question text.
# Including them only in the structured condition would introduce a
# prompt-rephrasing confound.
#
# S07 structured condition therefore receives only visual structure:
#
# - soft referent grounding
# - person-pair temporal geometry
# - uncertainty diagnostics
#
# =============================================================================

def fmt(value, digits=3):

    if value is None:
        return "unknown"

    try:
        return (
            f"{float(value):.{digits}f}"
        )

    except Exception:
        return "unknown"


def build_visual_evidence_text(
    s06,
):

    lines = []

    lines.append(
        "Auxiliary Structured Visual Evidence:"
    )

    # -------------------------------------------------------------------------
    # Visual referent grounding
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
                or
                item.get(
                    "referent_id"
                )
                or
                "referent"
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
                        f"{node_id}="
                        f"{fmt(weight)}"
                    )

            if rendered:

                lines.append(
                    f"  * {description}: "
                    + ", ".join(
                        rendered
                    )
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
    # Temporal pair geometry
    # -------------------------------------------------------------------------

    valid_pairs = [

        pair

        for pair in s06.get(
            "referent_pair_geometry",
            [],
        )

        if (
            pair.get(
                "status"
            )
            == "ok"
        )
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
                or
                pair.get(
                    "referent_a"
                )
                or
                "first referent"
            )

            b = (
                pair.get(
                    "description_b"
                )
                or
                pair.get(
                    "referent_b"
                )
                or
                "second referent"
            )

            g = pair.get(
                "aggregated_geometry",
                {},
            )

            lines.append(

                f"  * {a} <-> {b}: "

                f"co-visible={fmt(g.get('expected_co_visible_ratio'))}; "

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
# DATASET
# =============================================================================

class SocialIQMatchedDataset(
    Dataset
):

    def __init__(
        self,
        qa_path,
        s06_path,
        condition,
        max_samples=None,
    ):

        self.condition = condition

        # ---------------------------------------------------------------------
        # Load original Social-IQ
        # -------------------------------------------------------------------------

        raw_samples = load_json(
            qa_path
        )

        if not isinstance(
            raw_samples,
            list,
        ):

            raise RuntimeError(
                "social_iq_samples.json must be a JSON list."
            )

        if len(
            raw_samples
        ) != EXPECTED_SAMPLES:

            raise RuntimeError(
                f"Expected {EXPECTED_SAMPLES} original Social-IQ samples; "
                f"found {len(raw_samples)}"
            )

        # ---------------------------------------------------------------------
        # CRITICAL SANITIZATION
        #
        # Copy ONLY fields legally permitted during inference.
        #
        # answer / final_answer / solution / raw are deliberately not copied.
        # -------------------------------------------------------------------------

        sanitized = []

        for item in raw_samples:

            if item.get(
                "dataset"
            ) != "social_iq":

                raise RuntimeError(
                    f"Unexpected dataset for {item.get('sample_id')}"
                )

            sid = item.get(
                "sample_id"
            )

            problem = item.get(
                "problem"
            )

            options = item.get(
                "options"
            )

            video_path = item.get(
                "video_path"
            )

            if not sid:
                raise RuntimeError(
                    "Missing sample_id."
                )

            if not problem:
                raise RuntimeError(
                    f"Missing problem: {sid}"
                )

            if not isinstance(
                options,
                list,
            ) or len(options) != 4:

                raise RuntimeError(
                    f"Invalid options: {sid}"
                )

            if not video_path:
                raise RuntimeError(
                    f"Missing video_path: {sid}"
                )

            sanitized.append({

                "sample_id":
                    sid,

                "question":
                    str(
                        problem
                    ).strip(),

                "options":
                    list(
                        options
                    ),

                "video_path":
                    str(
                        video_path
                    ),
            })

        # ---------------------------------------------------------------------
        # Unique IDs
        # -------------------------------------------------------------------------

        ids = [
            x[
                "sample_id"
            ]
            for x in sanitized
        ]

        if len(
            set(ids)
        ) != EXPECTED_SAMPLES:

            raise RuntimeError(
                "Original Social-IQ IDs are not unique."
            )

        # ---------------------------------------------------------------------
        # Frozen S06
        # -------------------------------------------------------------------------

        s06_rows = load_jsonl(
            s06_path
        )

        if len(
            s06_rows
        ) != EXPECTED_SAMPLES:

            raise RuntimeError(
                f"S06 expected {EXPECTED_SAMPLES}; "
                f"found {len(s06_rows)}"
            )

        self.s06 = {}

        for row in s06_rows:

            sid = row.get(
                "sample_id"
            )

            if not sid:

                raise RuntimeError(
                    "S06 row missing sample_id."
                )

            if sid in self.s06:

                raise RuntimeError(
                    f"Duplicate S06 ID: {sid}"
                )

            self.s06[
                sid
            ] = row

        qa_id_set = set(
            ids
        )

        s06_id_set = set(
            self.s06.keys()
        )

        if qa_id_set != s06_id_set:

            raise RuntimeError(
                "Original Social-IQ and S06 sample IDs do not match."
            )

        # ---------------------------------------------------------------------
        # Optional smoke-test subset.
        #
        # Only an engineering function.
        # Never use --max_samples results for reported accuracy.
        # -------------------------------------------------------------------------

        if max_samples is not None:

            if max_samples <= 0:

                raise RuntimeError(
                    "--max_samples must be > 0"
                )

            sanitized = sanitized[
                :max_samples
            ]

        self.data = sanitized

        print("=" * 90)
        print("S07 DATASET VALIDATION")
        print("=" * 90)
        print(
            "Condition           :",
            condition,
        )
        print(
            "Loaded samples      :",
            len(
                self.data
            ),
        )
        print(
            "Original total      :",
            EXPECTED_SAMPLES,
        )
        print(
            "GT fields retained  : NO"
        )
        print(
            "Solution retained   : NO"
        )
        print(
            "S06 ID match        : PASS"
        )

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
        # THE ONLY EXPERIMENTAL DIFFERENCE
        # -------------------------------------------------------------------------

        if (
            self.condition
            == "structured"
        ):

            evidence = (
                build_visual_evidence_text(
                    self.s06[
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

            "Select the best answer. "
            "Return only one option letter: A, B, C, or D."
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
                str(
                    video_path
                )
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

    if args.condition not in {
        "baseline",
        "structured",
    }:

        raise RuntimeError(
            "Invalid condition."
        )

    print("=" * 100)
    print(
        "Social-IQ S07-v2 - Matched Qwen2.5-Omni Inference"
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
        "S06 visual evidence     :",
        args.condition
        == "structured",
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
        SocialIQMatchedDataset(

            qa_path=
                args.data_path,

            s06_path=
                args.s06_path,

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

        # Make sure output condition matches requested condition.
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

            prediction = (
                extract_option_letter(
                    output_text
                )
            )

            result = {

                "id":
                    sid,

                "condition":
                    args.condition,

                "prediction":
                    prediction,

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

                    "gt_available_to_inference":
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

        row.get(
            "prediction"
        )
        in {
            "A",
            "B",
            "C",
            "D",
        }

        for row in results
    )

    print()
    print("=" * 100)
    print(
        "S07 CONDITION FINISHED"
    )
    print("=" * 100)

    print(
        "Condition       :",
        args.condition,
    )

    print(
        "Results         :",
        len(
            results
        ),
    )

    print(
        "Parsed answers  :",
        parsed,
    )

    print(
        "Unparsed answers:",
        len(
            results
        )
        -
        parsed,
    )

    print(
        "Output          :",
        output_path,
    )

    print(
        "GT used         : NO"
    )

    print(
        "Accuracy scored : NO"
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
            "[NOTE] Smoke-test outputs must not be used for accuracy reporting."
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
            "structured",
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
        "--s06_path",
        default=
            str(
                DEFAULT_S06_PATH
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
            "Never use limited-run results for reported accuracy."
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
