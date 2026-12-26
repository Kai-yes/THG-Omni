#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
S17 — Matched Task-LoRA / Graph-LoRA formal training

Conditions
----------
task_lora:
    video + audio + question + options

graph_lora:
    video + audio + question + options
    + whitelisted structured visual evidence

Both conditions:
    - start from the same original Qwen2.5-Omni checkpoint
    - use the same 2,887 IntentTrain samples
    - use the same sample order
    - use the same optimizer and training budget
    - supervise only canonical answer option letters
    - never load IntentBench test annotations
"""

import argparse
import gc
import json
import math
import random
from pathlib import Path

import torch

from transformers import (
    Qwen2_5OmniProcessor,
)

import S16_train_qwen25omni_graph_lora_smoke as s16


# =============================================================================
# FROZEN FORMAL PROTOCOL
# =============================================================================

SEED = 42

VALID_CONDITIONS = {
    "task_lora",
    "graph_lora",
}

GRADIENT_ACCUMULATION_STEPS = 16
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0

CHECKPOINT_EVERY_STEPS = 50

DEFAULT_OUTPUT_ROOT = (
    s16.ROOT
    / "outputs/training/formal_v1"
)


# =============================================================================
# SAFE UTILITIES
# =============================================================================

def append_jsonl(path, row):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(
                row,
                ensure_ascii=False,
            )
            + "\n"
        )


def prepare_formal_samples(
    all_samples,
    social_index,
    mer_index,
    condition,
):
    if condition not in VALID_CONDITIONS:
        raise RuntimeError(
            f"Unsupported condition: {condition}"
        )

    prepared = []

    for row in all_samples:
        sample_id = row.get(
            "sample_id"
        )

        in_social = (
            sample_id in social_index
        )

        in_mer = (
            sample_id in mer_index
        )

        if in_social == in_mer:
            raise RuntimeError(
                f"Sample {sample_id} must match "
                "exactly one S06 dataset."
            )

        if in_social:
            dataset_name = "social_iq"
            evidence_row = social_index[
                sample_id
            ]

        else:
            dataset_name = "mer24"
            evidence_row = mer_index[
                sample_id
            ]

        # Canonical classification target.
        # final_answer and solution are never used.
        target_answer = (
            s16.normalize_answer(
                row.get("answer")
            )
        )

        if condition == "graph_lora":
            graph_text = (
                s16.build_graph_text(
                    evidence_row,
                    dataset_name,
                )
            )
        else:
            graph_text = ""

        sample = {
            "sample_id":
                sample_id,

            "dataset_name":
                dataset_name,

            "problem":
                row["problem"],

            "options":
                row["options"],

            "video_path":
                row["video_path"],

            "target_answer":
                target_answer,

            "graph_text":
                graph_text,
        }

        prepared.append(sample)

    if len(prepared) != 2887:
        raise RuntimeError(
            f"Expected 2887 training samples, "
            f"found {len(prepared)}."
        )

    social_count = sum(
        sample["dataset_name"]
        == "social_iq"
        for sample in prepared
    )

    mer_count = sum(
        sample["dataset_name"]
        == "mer24"
        for sample in prepared
    )

    if social_count != 2737:
        raise RuntimeError(
            f"Expected 2737 Social-IQ samples, "
            f"found {social_count}."
        )

    if mer_count != 150:
        raise RuntimeError(
            f"Expected 150 MER samples, "
            f"found {mer_count}."
        )

    generator = random.Random(
        SEED
    )

    generator.shuffle(
        prepared
    )

    return prepared


# =============================================================================
# TRAINING
# =============================================================================

def train(args):
    if args.condition not in VALID_CONDITIONS:
        raise RuntimeError(
            f"Invalid condition: "
            f"{args.condition}"
        )

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable."
        )

    free_bytes, total_bytes = (
        torch.cuda.mem_get_info()
    )

    free_gib = (
        free_bytes / 1024**3
    )

    total_gib = (
        total_bytes / 1024**3
    )

    print("=" * 100)
    print("S17 — MATCHED FORMAL LORA TRAINING")
    print("=" * 100)
    print("Condition:", args.condition)
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )
    print(
        "Initial free memory:",
        f"{free_gib:.2f} GiB",
    )
    print(
        "Total memory:",
        f"{total_gib:.2f} GiB",
    )

    if free_gib < args.minimum_free_gib:
        raise RuntimeError(
            f"Only {free_gib:.2f} GiB is free; "
            f"{args.minimum_free_gib:.2f} GiB "
            "is required."
        )

    output_dir = (
        Path(args.output_root)
        / args.condition
    )

    if output_dir.exists():
        existing_items = list(
            output_dir.iterdir()
        )

        if existing_items:
            raise RuntimeError(
                f"Output directory is not empty: "
                f"{output_dir}\n"
                "Do not overwrite or silently resume "
                "a formal condition."
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------

    all_samples = s16.load_json(
        args.sample_path
    )

    social_rows = s16.load_jsonl(
        args.social_s06_path
    )

    mer_rows = s16.load_jsonl(
        args.mer_s06_path
    )

    if len(all_samples) != 2887:
        raise RuntimeError(
            f"Expected 2887 all_samples rows, "
            f"found {len(all_samples)}."
        )

    social_index = (
        s16.index_by_sample_id(
            social_rows,
            "Social-IQ S06",
        )
    )

    mer_index = (
        s16.index_by_sample_id(
            mer_rows,
            "MER S06-v2",
        )
    )

    samples = prepare_formal_samples(
        all_samples,
        social_index,
        mer_index,
        args.condition,
    )

    expected_optimizer_steps = (
        math.ceil(
            len(samples)
            / GRADIENT_ACCUMULATION_STEPS
        )
    )

    safe_manifest = [
        {
            "training_order":
                index,

            "sample_id":
                sample["sample_id"],

            "dataset":
                sample["dataset_name"],

            "video_exists":
                Path(
                    sample["video_path"]
                ).exists(),

            "graph_used":
                args.condition
                == "graph_lora",

            "graph_characters":
                len(
                    sample["graph_text"]
                ),
        }
        for index, sample in enumerate(
            samples,
            start=1,
        )
    ]

    missing_videos = [
        row["sample_id"]
        for row in safe_manifest
        if not row["video_exists"]
    ]

    if missing_videos:
        raise RuntimeError(
            f"Missing {len(missing_videos)} "
            f"training videos. First IDs: "
            f"{missing_videos[:10]}"
        )

    s16.atomic_save_json(
        output_dir
        / "training_manifest_safe.json",
        safe_manifest,
    )

    protocol = {
        "condition":
            args.condition,

        "seed":
            SEED,

        "training_samples":
            len(samples),

        "social_iq_samples":
            2737,

        "mer_samples":
            150,

        "epochs":
            1,

        "gradient_accumulation_steps":
            GRADIENT_ACCUMULATION_STEPS,

        "expected_optimizer_steps":
            expected_optimizer_steps,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "max_grad_norm":
            MAX_GRAD_NORM,

        "lora_rank":
            s16.LORA_RANK,

        "lora_alpha":
            s16.LORA_ALPHA,

        "lora_dropout":
            s16.LORA_DROPOUT,

        "video_fps":
            s16.VIDEO_FPS,

        "video_min_pixels":
            s16.VIDEO_MIN_PIXELS,

        "video_max_pixels":
            s16.VIDEO_MAX_PIXELS,

        "answer_field":
            "answer",

        "final_answer_used":
            False,

        "solution_used":
            False,

        "intentbench_test_used":
            False,

        "structured_evidence_text_used":
            False,

        "visual_encoder_trained":
            False,

        "audio_encoder_trained":
            False,

        "input_hashes": {
            "all_samples":
                s16.file_sha256(
                    args.sample_path
                ),

            "social_s06":
                s16.file_sha256(
                    args.social_s06_path
                ),

            "mer_s06_v2":
                s16.file_sha256(
                    args.mer_s06_path
                ),
        },
    }

    s16.atomic_save_json(
        output_dir
        / "protocol.json",
        protocol,
    )

    # -------------------------------------------------------------------------
    # Model and processor
    # -------------------------------------------------------------------------

    processor = (
        Qwen2_5OmniProcessor
        .from_pretrained(
            str(args.model_path),
            local_files_only=True,
        )
    )

    model = s16.load_graph_lora_model(
        args.model_path
    )

    device = next(
        parameter.device
        for parameter in model.parameters()
    )

    model_dtype = next(
        parameter.dtype
        for parameter in model.parameters()
        if parameter.is_floating_point()
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    torch.cuda.reset_peak_memory_stats()

    log_path = (
        output_dir
        / "training_log.jsonl"
    )

    optimizer_steps = 0
    completed_samples = 0
    losses = []

    # -------------------------------------------------------------------------
    # One frozen epoch
    # -------------------------------------------------------------------------

    for sample_index, sample in enumerate(
        samples,
        start=1,
    ):
        group_start = (
            (
                (sample_index - 1)
                // GRADIENT_ACCUMULATION_STEPS
            )
            * GRADIENT_ACCUMULATION_STEPS
            + 1
        )

        group_end = min(
            group_start
            + GRADIENT_ACCUMULATION_STEPS
            - 1,
            len(samples),
        )

        current_group_size = (
            group_end
            - group_start
            + 1
        )

        try:
            (
                inputs,
                has_audio,
                supervised_tokens,
            ) = s16.encode_training_sample(
                processor,
                sample,
                device,
                model_dtype,
            )

            outputs = model(
                **inputs,
                use_cache=False,
            )

            raw_loss = outputs.loss

            if raw_loss is None:
                raise RuntimeError(
                    "Model returned no loss."
                )

            if not torch.isfinite(raw_loss):
                raise RuntimeError(
                    f"Non-finite loss at "
                    f"{sample['sample_id']}."
                )

            scaled_loss = (
                raw_loss
                / current_group_size
            )

            scaled_loss.backward()

            should_step = (
                sample_index == group_end
            )

            gradient_norm_value = None

            if should_step:
                gradient_norm = (
                    torch.nn.utils
                    .clip_grad_norm_(
                        trainable_parameters,
                        MAX_GRAD_NORM,
                    )
                )

                if not torch.isfinite(
                    gradient_norm
                ):
                    raise RuntimeError(
                        "Non-finite gradient norm."
                    )

                gradient_norm_value = float(
                    gradient_norm
                    .detach()
                    .float()
                    .cpu()
                    .item()
                )

                optimizer.step()

                optimizer.zero_grad(
                    set_to_none=True
                )

                optimizer_steps += 1

            loss_value = float(
                raw_loss
                .detach()
                .float()
                .cpu()
                .item()
            )

            losses.append(
                loss_value
            )

            completed_samples += 1

            peak_gib = (
                torch.cuda
                .max_memory_allocated(0)
                / 1024**3
            )

            record = {
                "sample_index":
                    sample_index,

                "sample_id":
                    sample["sample_id"],

                "dataset":
                    sample["dataset_name"],

                "condition":
                    args.condition,

                "has_audio":
                    has_audio,

                "loss":
                    loss_value,

                "supervised_tokens":
                    supervised_tokens,

                "optimizer_stepped":
                    should_step,

                "optimizer_step":
                    optimizer_steps,

                "gradient_norm":
                    gradient_norm_value,

                "peak_allocated_gib":
                    peak_gib,
            }

            append_jsonl(
                log_path,
                record,
            )

            if (
                sample_index == 1
                or sample_index % 10 == 0
                or should_step
                or sample_index == len(samples)
            ):
                recent_losses = (
                    losses[-20:]
                )

                recent_mean = (
                    sum(recent_losses)
                    / len(recent_losses)
                )

                print(
                    f"[{sample_index:04d}/"
                    f"{len(samples):04d}] "
                    f"{args.condition} | "
                    f"loss={loss_value:.6f} | "
                    f"recent20={recent_mean:.6f} | "
                    f"steps={optimizer_steps}/"
                    f"{expected_optimizer_steps} | "
                    f"peak={peak_gib:.2f} GiB"
                )

            if (
                should_step
                and optimizer_steps
                % CHECKPOINT_EVERY_STEPS
                == 0
            ):
                checkpoint_dir = (
                    output_dir
                    / "checkpoints"
                    / (
                        f"step_"
                        f"{optimizer_steps:04d}"
                    )
                )

                model.save_pretrained(
                    checkpoint_dir
                )

                checkpoint_state = {
                    "condition":
                        args.condition,

                    "optimizer_step":
                        optimizer_steps,

                    "completed_samples":
                        completed_samples,

                    "note":
                        (
                            "Adapter checkpoint only. "
                            "Formal final metrics must "
                            "use the final adapter."
                        ),
                }

                s16.atomic_save_json(
                    checkpoint_dir
                    / "checkpoint_state.json",
                    checkpoint_state,
                )

            del inputs
            del outputs
            del raw_loss
            del scaled_loss

            gc.collect()
            torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError as exc:
            gc.collect()
            torch.cuda.empty_cache()

            failure = {
                "condition":
                    args.condition,

                "status":
                    "CUDA_OOM",

                "completed_samples":
                    completed_samples,

                "optimizer_steps":
                    optimizer_steps,
            }

            s16.atomic_save_json(
                output_dir
                / "failure.json",
                failure,
            )

            raise RuntimeError(
                "CUDA OOM during formal training."
            ) from exc

        except Exception:
            emergency_dir = (
                output_dir
                / "emergency_adapter"
            )

            model.save_pretrained(
                emergency_dir
            )

            failure = {
                "condition":
                    args.condition,

                "status":
                    "FAILED",

                "completed_samples":
                    completed_samples,

                "optimizer_steps":
                    optimizer_steps,

                "emergency_adapter":
                    str(emergency_dir),
            }

            s16.atomic_save_json(
                output_dir
                / "failure.json",
                failure,
            )

            raise

    # -------------------------------------------------------------------------
    # Final checks and saving
    # -------------------------------------------------------------------------

    expected_completed_samples = len(samples)
    if completed_samples != expected_completed_samples:
        raise RuntimeError(
            f"Expected {expected_completed_samples} completed samples, "
            f"got {completed_samples}."
        )

    if (
        optimizer_steps
        != expected_optimizer_steps
    ):
        raise RuntimeError(
            f"Expected "
            f"{expected_optimizer_steps} "
            f"optimizer steps, got "
            f"{optimizer_steps}."
        )

    final_adapter_dir = (
        output_dir
        / "adapter"
    )

    model.save_pretrained(
        final_adapter_dir
    )

    processor.save_pretrained(
        output_dir
        / "processor"
    )

    peak_gib = (
        torch.cuda
        .max_memory_allocated(0)
        / 1024**3
    )

    summary = {
        "status":
            "PASS",

        "condition":
            args.condition,

        "completed_samples":
            completed_samples,

        "optimizer_steps":
            optimizer_steps,

        "mean_training_loss":
            sum(losses)
            / len(losses),

        "first_100_mean_loss":
            sum(losses[:100])
            / min(100, len(losses)),

        "last_100_mean_loss":
            sum(losses[-100:])
            / min(100, len(losses)),

        "minimum_loss":
            min(losses),

        "maximum_loss":
            max(losses),

        "peak_allocated_gib":
            peak_gib,

        "adapter_output":
            str(final_adapter_dir),

        "intentbench_test_used":
            False,

        "solution_used":
            False,
    }

    s16.atomic_save_json(
        output_dir
        / "summary.json",
        summary,
    )

    print("=" * 100)
    print("S17 FORMAL TRAINING FINISHED")
    print("=" * 100)
    print("Condition:", args.condition)
    print("Samples:", completed_samples)
    print("Optimizer steps:", optimizer_steps)
    print(
        "Mean training loss:",
        summary["mean_training_loss"],
    )
    print(
        "Peak allocated GiB:",
        peak_gib,
    )
    print("IntentBench test used: NO")
    print("Solution used: NO")
    print(
        "Adapter:",
        final_adapter_dir,
    )
    print("[PASS] Formal adapter saved.")
    print("=" * 100)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=sorted(
            VALID_CONDITIONS
        ),
    )

    parser.add_argument(
        "--model_path",
        type=Path,
        default=s16.DEFAULT_MODEL_PATH,
    )

    parser.add_argument(
        "--sample_path",
        type=Path,
        default=s16.DEFAULT_SAMPLE_PATH,
    )

    parser.add_argument(
        "--social_s06_path",
        type=Path,
        default=s16.DEFAULT_SOCIAL_S06_PATH,
    )

    parser.add_argument(
        "--mer_s06_path",
        type=Path,
        default=s16.DEFAULT_MER_S06_PATH,
    )

    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )

    parser.add_argument(
        "--minimum_free_gib",
        type=float,
        default=35.0,
    )

    return parser.parse_args()


if __name__ == "__main__":
    train(
        parse_args()
    )
