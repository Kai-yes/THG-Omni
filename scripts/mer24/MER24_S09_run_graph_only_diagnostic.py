#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MER24 S09: Text-only vs Graph-only diagnostic.

Conditions
----------
text_only:
    Question + six options.

graph_only:
    Question + six options
    + S06-v2 pure visual structured evidence.

Neither condition receives raw video or audio.

Important
---------
This is a post-S08 development/diagnostic experiment.
The 150 MER24 samples are no longer an untouched test set.

No GT-bearing field is read during inference.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import importlib.util
import json
from pathlib import Path

import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import (
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen2_5OmniProcessor,
)


ROOT = _thg.ROOT

S07_PATH = (
    ROOT
    / "scripts/mer24/"
    "MER24_S07_run_qwen25omni_matched_inference.py"
)

DEFAULT_MODEL_PATH = (
    str(_thg.OMNI)
)

DEFAULT_QA_PATH = (
    ROOT
    / "outputs/sample_lists/"
    "MER24_samples.json"
)

DEFAULT_EMOTION_S06_PATH = (
    ROOT
    / "outputs/mer24/"
    "s06_v2_emotion_aware_structured_evidence/"
    "mer24_s06_v2_emotion_aware_structured_evidence.jsonl"
)

EXPECTED_SAMPLES = 150
DEFAULT_MAX_NEW_TOKENS = 32

VALID_CONDITIONS = {
    "text_only",
    "graph_only",
}

SYSTEM_PROMPT = """
You are a multiple-choice reasoning assistant.

Answer the question using only the information provided in the
user message.

One or more options may be correct.

Auxiliary structured visual evidence may also be provided. If present,
treat it as uncertain supporting evidence. Do not interpret soft CLIP
compatibility scores as verified emotion labels, and do not infer social
relationships from geometry alone.

Return only the selected option letter or letters from A to F.
If multiple options are selected, separate them with commas.
Do not provide explanations.
""".strip()


def import_s07():
    if not S07_PATH.exists():
        raise FileNotFoundError(
            f"S07 source not found: {S07_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "mer24_s07_frozen",
        S07_PATH,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


S07 = import_s07()


class MER24GraphOnlyDataset(Dataset):

    def __init__(
        self,
        qa_path,
        emotion_s06_path,
        condition,
        max_samples=None,
    ):
        if condition not in VALID_CONDITIONS:
            raise RuntimeError(
                f"Invalid condition: {condition}"
            )

        self.condition = condition

        raw_samples = S07.load_json(
            qa_path
        )

        if not isinstance(raw_samples, list):
            raise RuntimeError(
                "MER24 sample list must be a JSON list."
            )

        if len(raw_samples) != EXPECTED_SAMPLES:
            raise RuntimeError(
                f"Expected {EXPECTED_SAMPLES} samples, "
                f"found {len(raw_samples)}."
            )

        # Copy inference-safe fields only.
        sanitized = []

        for item in raw_samples:
            sample_id = item.get(
                "sample_id"
            )

            problem = item.get(
                "problem"
            )

            options = item.get(
                "options"
            )

            if not sample_id:
                raise RuntimeError(
                    "Sample missing sample_id."
                )

            if not problem:
                raise RuntimeError(
                    f"Sample missing problem: {sample_id}"
                )

            if (
                not isinstance(options, list)
                or len(options) != 6
            ):
                raise RuntimeError(
                    f"Invalid options: {sample_id}"
                )

            sanitized.append({
                "sample_id":
                    str(sample_id),

                "question":
                    str(problem).strip(),

                "options":
                    list(options),
            })

        sample_ids = [
            item["sample_id"]
            for item in sanitized
        ]

        if len(set(sample_ids)) != EXPECTED_SAMPLES:
            raise RuntimeError(
                "MER24 sample IDs are not unique."
            )

        emotion_rows = S07.load_jsonl(
            emotion_s06_path
        )

        if len(emotion_rows) != EXPECTED_SAMPLES:
            raise RuntimeError(
                f"Expected {EXPECTED_SAMPLES} S06-v2 rows, "
                f"found {len(emotion_rows)}."
            )

        self.emotion_s06 = (
            S07.index_by_sample_id(
                emotion_rows,
                "Emotion S06-v2",
            )
        )

        if (
            set(self.emotion_s06)
            != set(sample_ids)
        ):
            raise RuntimeError(
                "QA and S06-v2 sample IDs do not match."
            )

        if max_samples is not None:
            if max_samples <= 0:
                raise RuntimeError(
                    "--max_samples must be greater than zero."
                )

            sanitized = sanitized[
                :max_samples
            ]

        self.data = sanitized

        print("=" * 90)
        print("MER24 S09 DATASET VALIDATION")
        print("=" * 90)
        print(
            "Condition              :",
            condition,
        )
        print(
            "Loaded samples         :",
            len(self.data),
        )
        print(
            "Original total         :",
            EXPECTED_SAMPLES,
        )
        print(
            "Raw video used         : NO"
        )
        print(
            "Raw audio used         : NO"
        )
        print(
            "Emotion S06 ID match   : PASS"
        )
        print(
            "GT fields retained     : NO"
        )
        print(
            "Solution retained      : NO"
        )
        print(
            "Post-S08 diagnostic    : YES"
        )
        print("=" * 90)

    def __len__(self):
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
            f"{S07.format_options(item['options'])}"
        )

        if self.condition == "graph_only":
            evidence = (
                S07.build_emotion_visual_evidence_text(
                    self.emotion_s06[
                        item["sample_id"]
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
            "If multiple options are correct, separate them "
            "with commas. "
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

        message = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": self.build_user_text(
                            item
                        ),
                    }
                ],
            },
        ]

        return {
            "id":
                item["sample_id"],

            "message":
                message,
        }


def collate_fn(batch):
    return batch


def main(args):
    if args.condition not in VALID_CONDITIONS:
        raise RuntimeError(
            "Invalid condition."
        )

    print("=" * 100)
    print(
        "MER24 S09 - Text-only vs Graph-only Diagnostic"
    )
    print("=" * 100)
    print(
        "Condition               :",
        args.condition,
    )
    print(
        "Model                   :",
        args.model_path,
    )
    print(
        "Raw video used          : NO"
    )
    print(
        "Raw audio used          : NO"
    )
    print(
        "Emotion graph used      :",
        args.condition == "graph_only",
    )
    print(
        "Question semantics cues : NO"
    )
    print(
        "GT / solution read      : NO"
    )
    print(
        "Accuracy computed       : NO"
    )
    print(
        "Post-S08 diagnostic     : YES"
    )
    print(
        "Max new tokens          :",
        args.max_new_tokens,
    )
    print()

    print(
        "Loading Qwen2.5-Omni Thinker..."
    )

    model = (
        Qwen2_5OmniThinkerForConditionalGeneration
        .from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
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

    dataset = MER24GraphOnlyDataset(
        qa_path=
            args.data_path,

        emotion_s06_path=
            args.emotion_s06_path,

        condition=
            args.condition,

        max_samples=
            args.max_samples,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    output_path = Path(
        args.output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists():
        old = S07.load_json(
            output_path
        )

        if not isinstance(old, list):
            raise RuntimeError(
                "Existing output must be a JSON list."
            )

        for row in old:
            if row.get("condition") != args.condition:
                raise RuntimeError(
                    "Existing output contains another condition."
                )

        results = old

        finished = {
            row["id"]
            for row in results
            if row.get("id")
        }

        print(
            "Resume:",
            len(finished),
        )

    else:
        results = []
        finished = set()

    for batch in tqdm(
        loader,
        total=len(loader),
    ):
        for sample in batch:
            sample_id = sample[
                "id"
            ]

            if sample_id in finished:
                continue

            text = (
                processor.apply_chat_template(
                    [
                        sample["message"]
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

            # Text input only: no video, image or audio tensor.
            inputs = processor(
                text=text,
                return_tensors="pt",
                padding=True,
            )

            inputs = (
                inputs
                .to(model.device)
                .to(model.dtype)
            )

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=
                        args.max_new_tokens,
                )

            generated_ids = output_ids[
                0,
                inputs.input_ids.shape[1]:
            ]

            output_text = (
                processor.decode(
                    generated_ids,
                    skip_special_tokens=True,
                )
                .strip()
            )

            prediction_set = (
                S07.extract_option_set(
                    output_text
                )
            )

            prediction = (
                S07.option_set_to_string(
                    prediction_set
                )
            )

            result = {
                "id":
                    sample_id,

                "condition":
                    args.condition,

                "prediction":
                    prediction,

                "prediction_set":
                    prediction_set,

                "raw_output":
                    output_text,

                "has_video":
                    False,

                "has_audio":
                    False,

                "protocol": {
                    "experiment":
                        "MER24_S09_graph_only_diagnostic",

                    "post_s08_development":
                        True,

                    "model_class":
                        "Qwen2_5OmniThinkerForConditionalGeneration",

                    "model_path":
                        args.model_path,

                    "max_new_tokens":
                        args.max_new_tokens,

                    "condition":
                        args.condition,

                    "raw_video_used":
                        False,

                    "raw_audio_used":
                        False,

                    "emotion_s06_v2_used":
                        args.condition == "graph_only",

                    "question_semantics_reformulation_used":
                        False,

                    "gt_available_to_inference":
                        False,

                    "multi_label":
                        True,

                    "option_labels":
                        list(S07.OPTION_LABELS),
                },
            }

            results.append(
                result
            )

            finished.add(
                sample_id
            )

            S07.atomic_save_json(
                output_path,
                results,
            )

    parsed = sum(
        isinstance(
            row.get("prediction_set"),
            list,
        )
        and len(
            row.get("prediction_set")
        ) >= 1
        for row in results
    )

    single_label = sum(
        isinstance(
            row.get("prediction_set"),
            list,
        )
        and len(
            row.get("prediction_set")
        ) == 1
        for row in results
    )

    multi_label = sum(
        isinstance(
            row.get("prediction_set"),
            list,
        )
        and len(
            row.get("prediction_set")
        ) >= 2
        for row in results
    )

    print()
    print("=" * 100)
    print(
        "S09 CONDITION FINISHED"
    )
    print("=" * 100)
    print(
        "Condition          :",
        args.condition,
    )
    print(
        "Results            :",
        len(results),
    )
    print(
        "Parsed answers     :",
        parsed,
    )
    print(
        "Unparsed answers   :",
        len(results) - parsed,
    )
    print(
        "Single-label preds :",
        single_label,
    )
    print(
        "Multi-label preds  :",
        multi_label,
    )
    print(
        "Raw video used     : NO"
    )
    print(
        "Raw audio used     : NO"
    )
    print(
        "GT used            : NO"
    )
    print(
        "Accuracy scored    : NO"
    )
    print(
        "Output             :",
        output_path,
    )

    if (
        args.max_samples is None
        and len(results) == EXPECTED_SAMPLES
    ):
        print(
            "[PASS] Full diagnostic inference completed."
        )

    elif (
        args.max_samples is not None
        and len(results) == args.max_samples
    ):
        print(
            "[PASS] Engineering smoke test completed."
        )

    else:
        print(
            "[WARN] Requested inference set is incomplete."
        )

    print("=" * 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=[
            "text_only",
            "graph_only",
        ],
    )

    parser.add_argument(
        "--model_path",
        default=DEFAULT_MODEL_PATH,
    )

    parser.add_argument(
        "--data_path",
        default=str(
            DEFAULT_QA_PATH
        ),
    )

    parser.add_argument(
        "--emotion_s06_path",
        default=str(
            DEFAULT_EMOTION_S06_PATH
        ),
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output_path",
        required=True,
    )

    args = parser.parse_args()

    main(args)
