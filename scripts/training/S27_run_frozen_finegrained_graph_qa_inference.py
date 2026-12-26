#!/usr/bin/env python3
"""S27: matched inference on the frozen S26 fine-grained Graph-QA test.

Conditions:
- frozen_video: base model with video/audio only;
- frozen_graph: base model with video/audio and low-level graph evidence;
- old_graph_lora: old Graph-LoRA with the same graph evidence;
- verified_graph_sft: S25 verified Graph-SFT LoRA with the same evidence.

S26 target/evidence labels are never loaded into inference samples.
Scoring is deferred to S28.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from qwen_omni_utils import process_mm_info
from transformers import (
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)

import S16_train_qwen25omni_graph_lora_smoke as s16


ROOT = _thg.ROOT

DEFAULT_MODEL_PATH = _thg.OMNI

DEFAULT_S26_PATH = (
    ROOT
    / "outputs/training/"
      "s26_frozen_finegrained_graph_qa_v1/"
      "s26_final_test.jsonl"
)

DEFAULT_S26_PROTOCOL = (
    ROOT
    / "outputs/training/"
      "s26_frozen_finegrained_graph_qa_v1/"
      "s26_protocol_and_freeze.json"
)

DEFAULT_OLD_GRAPH_ADAPTER = (
    ROOT
    / "outputs/training/formal_v1/"
      "graph_lora/adapter"
)

DEFAULT_VERIFIED_ADAPTER = (
    ROOT
    / "outputs/training/"
      "s25_verified_graph_sft_lora_v1/"
      "best_adapter_epoch_03"
)

DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "outputs/training/"
      "s27_frozen_finegrained_graph_qa_inference_v1"
)

EXPECTED_S26_SHA256 = (
    "7584a2a4216ab0143ad954f299d5b9ae"
    "c3a818fc89e222e6814117bead073d69"
)

EXPECTED_S25_CONFIG_SHA256 = (
    "6489aab636ee186ea64f16853d39fba3"
    "d9c3c7ba62dbd454c7d90e5c564d5805"
)

EXPECTED_S25_ADAPTER_SHA256 = (
    "5c7bc1ccaa0b9d6a51b2f08047cb5994"
    "dcc74d093ef716bd9207f5cdaefe709e"
)

VALID_CONDITIONS = (
    "frozen_video",
    "frozen_graph",
    "old_graph_lora",
    "verified_graph_sft",
)

GRAPH_CONDITIONS = {
    "frozen_graph",
    "old_graph_lora",
    "verified_graph_sft",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def atomic_json(
    path: Path,
    value,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    temporary = Path(str(path) + ".tmp")

    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def verify_hash(
    path: Path,
    expected: str,
) -> str:
    actual = sha256(path)

    if actual != expected:
        raise RuntimeError(
            f"Frozen hash mismatch for {path}\n"
            f"expected={expected}\n"
            f"actual={actual}"
        )

    return actual


def extract_choice(
    raw_output: str,
) -> str | None:
    """Extract one A/B/C answer without using the target."""

    text = str(raw_output or "").strip()
    if not text:
        return None

    answer_tags = re.findall(
        r"<answer>\s*([ABC])\s*</answer>",
        text,
        flags=re.IGNORECASE,
    )
    if answer_tags:
        return answer_tags[-1].upper()

    patterns = (
        r"(?:final\s+answer|answer|choice|option)"
        r"\s*(?:is|:|=)?\s*[\(\[]?([ABC])[\)\]]?",
        r"^\s*[\(\[]?([ABC])[\)\]]?[\s\.\,:;\-]*$",
    )

    for pattern in patterns:
        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if matches:
            return matches[-1].upper()

    standalone = re.findall(
        r"(?<![A-Za-z0-9])([ABC])(?![A-Za-z0-9])",
        text,
        flags=re.IGNORECASE,
    )
    if standalone:
        return standalone[-1].upper()

    return None


def prepare_samples(
    args,
) -> list[dict]:
    require_file(args.s26_path)
    require_file(args.s26_protocol)

    s26_hash = verify_hash(
        args.s26_path,
        EXPECTED_S26_SHA256,
    )

    protocol = json.loads(
        args.s26_protocol.read_text(
            encoding="utf-8"
        )
    )

    if protocol.get("status") != "PASS":
        raise RuntimeError(
            "S26 protocol status is not PASS"
        )

    if (
        protocol.get("s26_final_test_sha256")
        != s26_hash
    ):
        raise RuntimeError(
            "S26 protocol/output hash mismatch"
        )

    raw_rows = load_jsonl(args.s26_path)

    if len(raw_rows) != 172:
        raise RuntimeError(
            f"Expected 172 S26 rows, got {len(raw_rows)}"
        )

    samples = []

    for row in raw_rows:
        # Deliberately select only inference-safe fields.
        # target, evidence, and label_provenance are not copied.
        required = (
            "qa_id",
            "video_key",
            "video_path",
            "question",
            "choices",
            "graph_context",
            "task_type",
            "semantic_claim_type",
        )
        missing = [
            key
            for key in required
            if key not in row
        ]
        if missing:
            raise RuntimeError(
                f"S26 row missing fields: {missing}"
            )

        video_path = Path(
            str(row["video_path"])
        )
        if not video_path.is_file():
            raise FileNotFoundError(
                video_path
            )

        choices = row["choices"]
        if (
            not isinstance(choices, list)
            or len(choices) != 3
        ):
            raise RuntimeError(
                f"Expected three choices for {row['qa_id']}"
            )

        graph_context = str(
            row["graph_context"]
            or ""
        ).strip()
        if not graph_context:
            raise RuntimeError(
                f"Empty graph context for {row['qa_id']}"
            )

        graph_text = ""
        if args.condition in GRAPH_CONDITIONS:
            graph_text = (
                "Auxiliary structured visual evidence:\n"
                + graph_context
            )

        samples.append({
            "sample_id": str(row["qa_id"]),
            "video_key": str(row["video_key"]),
            "video_path": str(video_path),
            "problem": str(row["question"]),
            "options": [
                str(choice)
                for choice in choices
            ],
            "graph_text": graph_text,
            "task_type": str(row["task_type"]),
            "claim_type": str(
                row["semantic_claim_type"]
            ),
        })

    ids = [
        sample["sample_id"]
        for sample in samples
    ]
    if len(ids) != len(set(ids)):
        raise RuntimeError(
            "Duplicate S26 qa_id"
        )

    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise RuntimeError(
                "--max_samples must be positive"
            )
        samples = samples[:args.max_samples]

    return samples


def adapter_for_condition(
    args,
) -> Path | None:
    if args.condition in {
        "frozen_video",
        "frozen_graph",
    }:
        return None

    if args.condition == "old_graph_lora":
        return args.old_graph_adapter

    if args.condition == "verified_graph_sft":
        return args.verified_adapter

    raise RuntimeError(
        f"Unknown condition: {args.condition}"
    )


def verify_adapter(
    args,
    adapter_path: Path | None,
) -> None:
    if adapter_path is None:
        return

    config_path = (
        adapter_path / "adapter_config.json"
    )
    weight_path = (
        adapter_path / "adapter_model.safetensors"
    )

    require_file(config_path)
    require_file(weight_path)

    if args.condition == "verified_graph_sft":
        verify_hash(
            config_path,
            EXPECTED_S25_CONFIG_SHA256,
        )
        verify_hash(
            weight_path,
            EXPECTED_S25_ADAPTER_SHA256,
        )


def load_model(
    args,
):
    base = (
        Qwen2_5OmniThinkerForConditionalGeneration
        .from_pretrained(
            str(args.model_path),
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
            local_files_only=True,
        )
    )

    adapter_path = adapter_for_condition(
        args
    )
    verify_adapter(
        args,
        adapter_path,
    )

    if adapter_path is None:
        model = base
    else:
        model = PeftModel.from_pretrained(
            base,
            str(adapter_path),
            is_trainable=False,
        )

    model.eval()
    return model, adapter_path


def output_path_for(
    args,
) -> Path:
    if args.output_path is not None:
        return args.output_path

    if args.max_samples is None:
        return (
            args.output_root
            / "formal_v1"
            / f"{args.condition}_172.json"
        )

    return (
        args.output_root
        / "smoke"
        / (
            f"{args.condition}_"
            f"{args.max_samples}.json"
        )
    )


def build_messages(
    sample: dict,
):
    # Reuse the exact S16 training-time message constructor,
    # while explicitly excluding the answer.
    return s16.build_messages(
        sample,
        sample["graph_text"],
        include_answer=False,
    )


def clear_cuda() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(
    args,
) -> None:
    samples = prepare_samples(args)
    adapter_path = adapter_for_condition(
        args
    )
    verify_adapter(
        args,
        adapter_path,
    )

    type_counts = Counter(
        sample["claim_type"]
        for sample in samples
    )

    if args.preflight_only:
        print("=" * 108)
        print("S27 CPU PREFLIGHT")
        print("Condition:", args.condition)
        print("Samples:", len(samples))
        print("Claim types:", dict(type_counts))
        print(
            "Graph supplied:",
            "YES"
            if args.condition in GRAPH_CONDITIONS
            else "NO",
        )
        print(
            "Adapter:",
            adapter_path,
        )
        print(
            "S26 hash verified:",
            "YES",
        )
        print(
            "Target/evidence loaded:",
            "NO",
        )
        print(
            "Accuracy scored:",
            "NO",
        )
        print(
            "[PASS] Preflight completed "
            "without loading the model."
        )
        print("=" * 108)
        return

    output_path = output_path_for(args)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.is_file():
        results = json.loads(
            output_path.read_text(
                encoding="utf-8"
            )
        )
        if not isinstance(results, list):
            raise RuntimeError(
                "Existing S27 output is not a list"
            )
    else:
        results = []

    expected_ids = {
        sample["sample_id"]
        for sample in samples
    }
    finished = set()

    for row in results:
        if row.get("condition") != args.condition:
            raise RuntimeError(
                "Existing output contains "
                "another condition"
            )

        sample_id = row.get("id")

        if (
            not sample_id
            or sample_id not in expected_ids
            or sample_id in finished
        ):
            raise RuntimeError(
                "Invalid or duplicate existing result: "
                f"{sample_id}"
            )

        finished.add(sample_id)

    print("=" * 108)
    print(
        "S27 FROZEN FINE-GRAINED GRAPH-QA INFERENCE"
    )
    print(
        "Condition:",
        args.condition,
    )
    print(
        "Requested samples:",
        len(samples),
    )
    print(
        "Resume results:",
        len(finished),
    )
    print(
        "Graph supplied:",
        "YES"
        if args.condition in GRAPH_CONDITIONS
        else "NO",
    )
    print(
        "Adapter:",
        adapter_path,
    )
    print(
        "Target/evidence loaded:",
        "NO",
    )
    print(
        "Accuracy scored:",
        "NO",
    )

    processor = (
        Qwen2_5OmniProcessor
        .from_pretrained(
            str(args.model_path),
            local_files_only=True,
        )
    )
    model, adapter_path = load_model(args)

    for index, sample in enumerate(
        samples,
        1,
    ):
        sample_id = sample["sample_id"]

        if sample_id in finished:
            print(
                f"[{index:04d}/{len(samples):04d}] "
                "SKIP"
            )
            continue

        messages = None
        audios = None
        images = None
        videos = None
        inputs = None
        output_ids = None
        generated_ids = None

        try:
            messages, has_audio = build_messages(
                sample
            )

            audios, images, videos = process_mm_info(
                messages,
                use_audio_in_video=False,
            )

            text = processor.apply_chat_template(
                [messages],
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = processor(
                text=text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            )

            inputs = (
                inputs
                .to(model.device)
                .to(model.dtype)
            )

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )

            generated_ids = output_ids[
                0,
                inputs.input_ids.shape[1]:,
            ]

            raw_output = processor.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()

            prediction = extract_choice(
                raw_output
            )

            result = {
                "id": sample_id,
                "video_key": sample["video_key"],
                "condition": args.condition,
                "task_type": sample["task_type"],
                "claim_type": sample["claim_type"],
                "prediction": prediction,
                "parsed": prediction in {
                    "A",
                    "B",
                    "C",
                },
                "raw_output": raw_output,
                "has_audio": bool(has_audio),
                "graph_supplied":
                    args.condition
                    in GRAPH_CONDITIONS,
                "s26_sha256":
                    EXPECTED_S26_SHA256,
            }

            results.append(result)
            finished.add(sample_id)

            atomic_json(
                output_path,
                results,
            )

            print(
                f"[{index:04d}/{len(samples):04d}] "
                f"{sample_id} | "
                f"prediction={prediction} | "
                f"parsed="
                f"{'YES' if result['parsed'] else 'NO'}"
            )

        except torch.cuda.OutOfMemoryError as exc:
            clear_cuda()
            raise RuntimeError(
                "CUDA OOM during S27 inference. "
                "The completed rows have already been saved."
            ) from exc

        finally:
            del messages
            del audios
            del images
            del videos
            del inputs
            del output_ids
            del generated_ids
            clear_cuda()

    result_by_id = {
        row["id"]: row
        for row in results
        if row.get("id") in expected_ids
    }
    final_results = [
        result_by_id[sample["sample_id"]]
        for sample in samples
        if sample["sample_id"] in result_by_id
    ]

    if len(final_results) != len(samples):
        raise RuntimeError(
            "S27 result count mismatch: "
            f"{len(final_results)}/{len(samples)}"
        )

    if len({
        row["id"]
        for row in final_results
    }) != len(final_results):
        raise RuntimeError(
            "Duplicate IDs in S27 result"
        )

    atomic_json(
        output_path,
        final_results,
    )

    parsed_count = sum(
        bool(row.get("parsed"))
        for row in final_results
    )
    prediction_counts = Counter(
        str(row.get("prediction"))
        for row in final_results
    )

    summary = {
        "status":
            "PASS"
            if parsed_count == len(final_results)
            else "FAIL",
        "condition": args.condition,
        "rows": len(final_results),
        "parsed": parsed_count,
        "prediction_counts":
            dict(prediction_counts),
        "graph_supplied":
            args.condition
            in GRAPH_CONDITIONS,
        "adapter":
            str(adapter_path)
            if adapter_path is not None
            else None,
        "s26_sha256":
            EXPECTED_S26_SHA256,
        "prediction_sha256":
            sha256(output_path),
        "target_or_evidence_loaded":
            False,
        "accuracy_scored":
            False,
    }

    summary_path = output_path.with_name(
        output_path.stem
        + "_summary.json"
    )
    atomic_json(
        summary_path,
        summary,
    )

    print("=" * 108)
    print("S27 INFERENCE FINISHED")
    print("Condition:", args.condition)
    print("Rows:", len(final_results))
    print(
        "Parsed:",
        parsed_count,
        "/",
        len(final_results),
    )
    print(
        "Prediction counts:",
        dict(prediction_counts),
    )
    print(
        "Output:",
        output_path,
    )
    print(
        "Prediction SHA256:",
        summary["prediction_sha256"],
    )
    print(
        "Target/evidence loaded:",
        "NO",
    )
    print(
        "Accuracy scored:",
        "NO",
    )
    print(
        "FINAL_AUDIT:",
        summary["status"],
    )
    print("=" * 108)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=VALID_CONDITIONS,
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument(
        "--s26_path",
        type=Path,
        default=DEFAULT_S26_PATH,
    )
    parser.add_argument(
        "--s26_protocol",
        type=Path,
        default=DEFAULT_S26_PROTOCOL,
    )
    parser.add_argument(
        "--old_graph_adapter",
        type=Path,
        default=DEFAULT_OLD_GRAPH_ADAPTER,
    )
    parser.add_argument(
        "--verified_adapter",
        type=Path,
        default=DEFAULT_VERIFIED_ADAPTER,
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--output_path",
        type=Path,
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--max_samples",
        type=int,
    )
    parser.add_argument(
        "--preflight_only",
        action="store_true",
    )

    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
