#!/usr/bin/env python3
"""S25: three-epoch Qwen2.5-Omni LoRA training on the frozen S24 Graph-SFT data.

The implementation deliberately reuses the model, processor, video/audio
encoding, answer-token masking, and LoRA configuration from S16/S17.  Only the
frozen S24 train/development data interface and the three-epoch protocol are
new.  No final-test or benchmark annotation file is opened.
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
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import Qwen2_5OmniProcessor

import S16_train_qwen25omni_graph_lora_smoke as s16


ROOT = _thg.ROOT
DEFAULT_S24_ROOT = ROOT / "outputs/training/s24_verified_graph_sft_dataset_v1"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/training/s25_verified_graph_sft_lora_v1"

SEED = 42
FORMAL_EPOCHS = 3
GRADIENT_ACCUMULATION_STEPS = 16
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0
CHECKPOINT_EVERY_STEPS = 50
MAX_GRAPH_CHARACTERS = 12000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                raise RuntimeError(f"Invalid JSONL line {line_number}: {path}") from exc
            if not isinstance(row, dict):
                raise RuntimeError(f"Non-object JSONL line {line_number}: {path}")
            rows.append(row)
    return rows


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def stable_key(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def target_to_option_letters(answer, choices: list, sample_kind: str, qa_id: str) -> str:
    """Convert the two frozen S24 target encodings without changing labels.

    S23A deterministic rows store the correct choice *content* in target.answer.
    S24 semantic rows store the already counterbalanced option letter (A/B).
    """
    if sample_kind == "humanomni_verified_semantic_qa":
        return s16.normalize_answer(answer)

    if sample_kind != "deterministic_graph_qa":
        raise RuntimeError(f"Unexpected sample_kind for {qa_id}: {sample_kind}")

    answer_text = str(answer).strip()
    exact_matches = [
        index for index, choice in enumerate(choices)
        if str(choice).strip() == answer_text
    ]
    if len(exact_matches) != 1:
        raise RuntimeError(
            f"Deterministic target must match exactly one choice for {qa_id}; "
            f"matches={len(exact_matches)}"
        )
    index = exact_matches[0]
    if index >= len(s16.OPTION_LABELS):
        raise RuntimeError(f"Choice index out of range for {qa_id}: {index}")
    return s16.OPTION_LABELS[index]


def prepare_row(row: dict, expected_split: str) -> dict:
    required = (
        "qa_id", "split", "sample_kind", "task_type", "question",
        "choices", "target", "graph_context", "video_key", "video_path",
    )
    missing = [key for key in required if key not in row]
    if missing:
        raise RuntimeError(f"{row.get('qa_id')} missing fields: {missing}")
    if row["split"] != expected_split:
        raise RuntimeError(f"Unexpected split for {row['qa_id']}: {row['split']}")
    if row["sample_kind"] not in {
        "deterministic_graph_qa", "humanomni_verified_semantic_qa"
    }:
        raise RuntimeError(f"Unexpected sample_kind: {row['sample_kind']}")
    if not isinstance(row["choices"], list) or not 2 <= len(row["choices"]) <= 6:
        raise RuntimeError(f"Invalid choices for {row['qa_id']}")
    target = row["target"]
    if not isinstance(target, dict) or "answer" not in target:
        raise RuntimeError(f"Invalid target for {row['qa_id']}")
    answer = target_to_option_letters(
        target["answer"], row["choices"], row["sample_kind"], row["qa_id"]
    )
    graph_context = str(row["graph_context"] or "").strip()
    if not graph_context:
        raise RuntimeError(f"Empty graph_context for {row['qa_id']}")
    if len(graph_context) > MAX_GRAPH_CHARACTERS:
        graph_context = graph_context[:MAX_GRAPH_CHARACTERS] + "\n[TRUNCATED]"
    video_path = Path(str(row["video_path"]))
    return {
        "sample_id": row["qa_id"],
        "dataset_name": str(row.get("source_dataset") or "graph_sft"),
        "problem": str(row["question"]),
        "options": [str(item) for item in row["choices"]],
        "video_path": str(video_path),
        "target_answer": answer,
        "graph_text": "Auxiliary structured visual evidence:\n" + graph_context,
        "sample_kind": row["sample_kind"],
        "task_type": row["task_type"],
        "video_key": row["video_key"],
    }


def validate_and_prepare(s24_root: Path):
    protocol_path = s24_root / "s24_protocol_and_freeze.json"
    train_path = s24_root / "s24_train.jsonl"
    development_path = s24_root / "s24_development.jsonl"
    for path in (protocol_path, train_path, development_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    protocol = load_json(protocol_path)
    if protocol.get("final_test_loaded") is not False:
        raise RuntimeError("S24 protocol does not certify final_test_loaded=FALSE")
    if protocol.get("benchmark_ground_truth_used") is not False:
        raise RuntimeError("S24 protocol does not certify benchmark_ground_truth_used=FALSE")
    expected = protocol.get("products", {})
    for split, path in (("train", train_path), ("development", development_path)):
        frozen_hash = expected.get(split, {}).get("sha256")
        actual_hash = sha256(path)
        if not frozen_hash or actual_hash != frozen_hash:
            raise RuntimeError(f"S24 {split} hash mismatch")
    raw_train = load_jsonl(train_path)
    raw_dev = load_jsonl(development_path)
    if len(raw_train) != 2555 or len(raw_dev) != 609:
        raise RuntimeError(f"Expected S24 sizes 2555/609, got {len(raw_train)}/{len(raw_dev)}")
    train = [prepare_row(row, "train") for row in raw_train]
    development = [prepare_row(row, "development") for row in raw_dev]
    for name, rows in (("train", train), ("development", development)):
        ids = [row["sample_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"Duplicate {name} qa_id")
    train_videos = {row["video_key"] for row in train}
    dev_videos = {row["video_key"] for row in development}
    if train_videos & dev_videos:
        raise RuntimeError("Train/development video leakage")
    missing_videos = [row["sample_id"] for row in train + development
                      if not Path(row["video_path"]).is_file()]
    if missing_videos:
        raise RuntimeError(f"Missing {len(missing_videos)} videos; first IDs: {missing_videos[:10]}")
    return protocol_path, train_path, development_path, train, development


def safe_manifest(rows: list[dict], split: str) -> list[dict]:
    return [
        {
            "split": split,
            "qa_id": row["sample_id"],
            "sample_kind": row["sample_kind"],
            "task_type": row["task_type"],
            "video_key": row["video_key"],
            "video_exists": Path(row["video_path"]).is_file(),
            "choice_count": len(row["options"]),
            "graph_characters": len(row["graph_text"]),
        }
        for row in rows
    ]


def smoke_subset(rows: list[dict], split: str) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_kind"]].append(row)
    selected = []
    for kind in ("deterministic_graph_qa", "humanomni_verified_semantic_qa"):
        candidates = sorted(grouped[kind], key=lambda x: stable_key("S25SMOKE", split, x["sample_id"]))
        if not candidates:
            raise RuntimeError(f"No smoke candidate for {split}/{kind}")
        selected.append(candidates[0])
    return selected


def clear_batch(*objects) -> None:
    for obj in objects:
        del obj
    gc.collect()
    torch.cuda.empty_cache()


def evaluate(model, processor, rows, device, model_dtype, epoch, log_path):
    model.eval()
    losses = []
    kind_losses = defaultdict(list)
    with torch.inference_mode():
        for index, sample in enumerate(rows, 1):
            inputs, has_audio, supervised_tokens = s16.encode_training_sample(
                processor, sample, device, model_dtype
            )
            outputs = model(**inputs, use_cache=False)
            raw_loss = outputs.loss
            if raw_loss is None or not torch.isfinite(raw_loss):
                raise RuntimeError(f"Invalid development loss: {sample['sample_id']}")
            loss_value = float(raw_loss.detach().float().cpu().item())
            losses.append(loss_value)
            kind_losses[sample["sample_kind"]].append(loss_value)
            append_jsonl(log_path, {
                "epoch": epoch, "sample_index": index,
                "qa_id": sample["sample_id"], "sample_kind": sample["sample_kind"],
                "task_type": sample["task_type"], "has_audio": has_audio,
                "supervised_tokens": supervised_tokens, "loss": loss_value,
            })
            del inputs, outputs, raw_loss
            gc.collect()
            torch.cuda.empty_cache()
            if index == 1 or index % 100 == 0 or index == len(rows):
                print(f"[dev {index:04d}/{len(rows):04d}] epoch={epoch} mean_loss={sum(losses)/len(losses):.6f}")
    model.train()
    return {
        "mean_loss": sum(losses) / len(losses),
        "sample_count": len(losses),
        "mean_loss_by_sample_kind": {
            kind: sum(values) / len(values) for kind, values in sorted(kind_losses.items())
        },
    }


def train(args) -> None:
    protocol_path, train_path, dev_path, train_rows, dev_rows = validate_and_prepare(args.s24_root)

    if args.preflight_only:
        print("=" * 108)
        print("S25 CPU PREFLIGHT")
        print("Train rows:", len(train_rows))
        print("Development rows:", len(dev_rows))
        print("Train kinds:", dict(Counter(x["sample_kind"] for x in train_rows)))
        print("Development kinds:", dict(Counter(x["sample_kind"] for x in dev_rows)))
        print("Train/development video overlap: 0")
        print("All videos resolved: YES")
        print("Final test loaded: NO")
        print("[PASS] Preflight completed without loading the model.")
        return

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_gib = free_bytes / 1024**3
    if free_gib < args.minimum_free_gib:
        raise RuntimeError(f"Only {free_gib:.2f} GiB free; {args.minimum_free_gib:.2f} GiB required")

    formal = not args.smoke
    epochs = FORMAL_EPOCHS if formal else 1
    output_dir = args.output_dir if formal else args.output_dir.parent / (args.output_dir.name + "_smoke")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        train_rows = smoke_subset(train_rows, "train")
        dev_rows = smoke_subset(dev_rows, "development")

    atomic_json(output_dir / "training_manifest_safe.json", safe_manifest(train_rows, "train"))
    atomic_json(output_dir / "development_manifest_safe.json", safe_manifest(dev_rows, "development"))

    expected_steps_per_epoch = math.ceil(len(train_rows) / GRADIENT_ACCUMULATION_STEPS)
    run_protocol = {
        "schema_version": "s25_v1", "mode": "formal" if formal else "smoke",
        "seed": SEED, "epochs": epochs, "train_samples": len(train_rows),
        "development_samples": len(dev_rows),
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "expected_optimizer_steps_per_epoch": expected_steps_per_epoch,
        "expected_optimizer_steps_total": expected_steps_per_epoch * epochs,
        "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "max_grad_norm": MAX_GRAD_NORM, "lora_rank": s16.LORA_RANK,
        "lora_alpha": s16.LORA_ALPHA, "lora_dropout": s16.LORA_DROPOUT,
        "video_fps": s16.VIDEO_FPS, "video_min_pixels": s16.VIDEO_MIN_PIXELS,
        "video_max_pixels": s16.VIDEO_MAX_PIXELS,
        "development_selection_metric": "mean_answer_token_loss",
        "input_hashes": {"s24_protocol": sha256(protocol_path),
                         "s24_train": sha256(train_path), "s24_development": sha256(dev_path)},
        "final_test_loaded": False, "benchmark_gt_used": False,
        "benchmark_questions_answers_options_solutions_predictions_used": False,
        "visual_encoder_trained": False, "audio_encoder_trained": False,
    }
    atomic_json(output_dir / "protocol.json", run_protocol)

    print("=" * 108)
    print("S25 VERIFIED GRAPH-SFT LORA TRAINING")
    print("Mode:", run_protocol["mode"])
    print("GPU:", torch.cuda.get_device_name(0))
    print("Free / total GiB:", f"{free_gib:.2f} / {total_bytes/1024**3:.2f}")
    print("Train / development:", len(train_rows), "/", len(dev_rows))
    print("Epochs:", epochs)

    processor = Qwen2_5OmniProcessor.from_pretrained(
        str(args.model_path), local_files_only=True
    )
    model = s16.load_graph_lora_model(args.model_path)
    device = next(parameter.device for parameter in model.parameters())
    model_dtype = next(parameter.dtype for parameter in model.parameters() if parameter.is_floating_point())
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    train_log = output_dir / "training_log.jsonl"
    dev_log = output_dir / "development_log.jsonl"
    global_step = 0
    completed = 0
    all_losses = []
    epoch_summaries = []
    best_dev_loss = float("inf")
    best_epoch = None
    best_adapter = None

    try:
        for epoch in range(1, epochs + 1):
            epoch_rows = list(train_rows)
            random.Random(SEED + epoch - 1).shuffle(epoch_rows)
            epoch_losses = []
            for sample_index, sample in enumerate(epoch_rows, 1):
                group_start = ((sample_index - 1) // GRADIENT_ACCUMULATION_STEPS) * GRADIENT_ACCUMULATION_STEPS + 1
                group_end = min(group_start + GRADIENT_ACCUMULATION_STEPS - 1, len(epoch_rows))
                group_size = group_end - group_start + 1
                inputs, has_audio, supervised_tokens = s16.encode_training_sample(
                    processor, sample, device, model_dtype
                )
                outputs = model(**inputs, use_cache=False)
                raw_loss = outputs.loss
                if raw_loss is None or not torch.isfinite(raw_loss):
                    raise RuntimeError(f"Invalid loss at {sample['sample_id']}")
                (raw_loss / group_size).backward()
                should_step = sample_index == group_end
                gradient_norm_value = None
                if should_step:
                    gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
                    if not torch.isfinite(gradient_norm):
                        raise RuntimeError("Non-finite gradient norm")
                    gradient_norm_value = float(gradient_norm.detach().float().cpu().item())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                loss_value = float(raw_loss.detach().float().cpu().item())
                epoch_losses.append(loss_value)
                all_losses.append(loss_value)
                completed += 1
                peak_gib = torch.cuda.max_memory_allocated(0) / 1024**3
                append_jsonl(train_log, {
                    "epoch": epoch, "sample_index": sample_index, "qa_id": sample["sample_id"],
                    "sample_kind": sample["sample_kind"], "task_type": sample["task_type"],
                    "has_audio": has_audio, "loss": loss_value,
                    "supervised_tokens": supervised_tokens, "optimizer_stepped": should_step,
                    "optimizer_step": global_step, "gradient_norm": gradient_norm_value,
                    "peak_allocated_gib": peak_gib,
                })
                del inputs, outputs, raw_loss
                gc.collect()
                torch.cuda.empty_cache()
                if sample_index == 1 or sample_index % 10 == 0 or should_step or sample_index == len(epoch_rows):
                    recent = epoch_losses[-20:]
                    print(f"[E{epoch} {sample_index:04d}/{len(epoch_rows):04d}] loss={loss_value:.6f} "
                          f"recent20={sum(recent)/len(recent):.6f} steps={global_step}/"
                          f"{expected_steps_per_epoch*epochs} peak={peak_gib:.2f} GiB")
                if should_step and global_step % CHECKPOINT_EVERY_STEPS == 0:
                    checkpoint = output_dir / "checkpoints" / f"step_{global_step:04d}"
                    model.save_pretrained(checkpoint)
                    atomic_json(checkpoint / "checkpoint_state.json", {
                        "epoch": epoch, "optimizer_step": global_step,
                        "completed_training_presentations": completed,
                        "note": "Adapter checkpoint only; use best_adapter from summary for evaluation.",
                    })

            development = evaluate(model, processor, dev_rows, device, model_dtype, epoch, dev_log)
            epoch_adapter = output_dir / "epoch_adapters" / f"epoch_{epoch:02d}"
            model.save_pretrained(epoch_adapter)
            epoch_summary = {
                "epoch": epoch, "training_mean_loss": sum(epoch_losses) / len(epoch_losses),
                "development": development, "optimizer_step": global_step,
                "adapter": str(epoch_adapter),
            }
            epoch_summaries.append(epoch_summary)
            atomic_json(output_dir / f"epoch_{epoch:02d}_summary.json", epoch_summary)
            if development["mean_loss"] < best_dev_loss:
                best_dev_loss = development["mean_loss"]
                best_epoch = epoch
                best_adapter = output_dir / f"best_adapter_epoch_{epoch:02d}"
                model.save_pretrained(best_adapter)
                atomic_json(output_dir / "best_checkpoint.json", {
                    "best_epoch": best_epoch, "development_mean_loss": best_dev_loss,
                    "adapter": str(best_adapter),
                })
            print(f"[EPOCH {epoch} PASS] train_loss={epoch_summary['training_mean_loss']:.6f} "
                  f"dev_loss={development['mean_loss']:.6f} best_epoch={best_epoch}")

    except torch.cuda.OutOfMemoryError as exc:
        gc.collect()
        torch.cuda.empty_cache()
        atomic_json(output_dir / "failure.json", {
            "status": "CUDA_OOM", "completed_training_presentations": completed,
            "optimizer_steps": global_step,
        })
        raise RuntimeError("CUDA OOM during S25 training") from exc
    except Exception:
        emergency = output_dir / "emergency_adapter"
        model.save_pretrained(emergency)
        atomic_json(output_dir / "failure.json", {
            "status": "FAILED", "completed_training_presentations": completed,
            "optimizer_steps": global_step, "emergency_adapter": str(emergency),
        })
        raise

    expected_completed = len(train_rows) * epochs
    expected_steps = expected_steps_per_epoch * epochs
    if completed != expected_completed or global_step != expected_steps:
        raise RuntimeError(f"Completion mismatch: samples {completed}/{expected_completed}, steps {global_step}/{expected_steps}")
    final_adapter = output_dir / "final_adapter"
    model.save_pretrained(final_adapter)
    processor.save_pretrained(output_dir / "processor")
    summary = {
        "status": "PASS", "mode": run_protocol["mode"], "epochs": epochs,
        "training_presentations": completed, "optimizer_steps": global_step,
        "mean_training_loss": sum(all_losses) / len(all_losses),
        "epoch_summaries": epoch_summaries, "best_epoch": best_epoch,
        "best_development_mean_loss": best_dev_loss, "best_adapter": str(best_adapter),
        "final_adapter": str(final_adapter),
        "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 1024**3,
        "final_test_loaded": False, "benchmark_gt_used": False,
    }
    atomic_json(output_dir / "summary.json", summary)
    print("=" * 108)
    print("S25 TRAINING FINISHED")
    print("Mode:", summary["mode"])
    print("Training presentations:", completed)
    print("Optimizer steps:", global_step)
    print("Best epoch:", best_epoch)
    print("Best development mean loss:", best_dev_loss)
    print("Best adapter:", best_adapter)
    print("Final test loaded: NO")
    print("Benchmark GT used: NO")
    print("FINAL_AUDIT: PASS")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=Path, default=s16.DEFAULT_MODEL_PATH)
    parser.add_argument("--s24_root", type=Path, default=DEFAULT_S24_ROOT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--minimum_free_gib", type=float, default=35.0)
    parser.add_argument("--preflight_only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.preflight_only and args.smoke:
        parser.error("Choose either --preflight_only or --smoke")
    return args


if __name__ == "__main__":
    train(parse_args())
