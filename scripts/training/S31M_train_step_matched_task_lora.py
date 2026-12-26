#!/usr/bin/env python3
"""Step-matched Task-LoRA control for the formal positive Graph-SFT run."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = _thg.ROOT
TRAINING = ROOT / "scripts/training"
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

import S16_train_qwen25omni_graph_lora_smoke as s16
import S17_train_qwen25omni_matched_lora as s17

TARGET_PRESENTATIONS = 7339 * 3
EXPECTED_OPTIMIZER_STEPS = math.ceil(TARGET_PRESENTATIONS / s17.GRADIENT_ACCUMULATION_STEPS)
DEFAULT_OUTPUT_ROOT = ROOT / "outputs/training/s31m_step_matched_task_lora_v1"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def s17_default_args():
    old = list(sys.argv)
    try:
        sys.argv = ["S17_train_qwen25omni_matched_lora.py", "--condition", "task_lora"]
        return s17.parse_args()
    finally:
        sys.argv = old


ORIGINAL_PREPARE = s17.prepare_formal_samples


def make_scheduler(target):
    def scheduled(all_samples, social_index, mer_index, condition):
        if condition != "task_lora":
            raise RuntimeError("S31M supports task_lora only")
        base = ORIGINAL_PREPARE(all_samples, social_index, mer_index, condition)
        if len(base) != 2887:
            raise RuntimeError(f"expected 2887 base task samples, got {len(base)}")
        output = []
        for presentation_index in range(target):
            source = base[presentation_index % len(base)]
            item = dict(source)
            item["base_sample_id"] = source["sample_id"]
            item["presentation_index"] = presentation_index + 1
            item["training_cycle"] = presentation_index // len(base) + 1
            # Keep the canonical ID in the prompt/log while making every
            # presentation traceable in the safe training manifest.
            output.append(item)
        return output
    return scheduled


def load_base(args):
    all_samples = s16.load_json(args.sample_path)
    social_rows = s16.load_jsonl(args.social_s06_path)
    mer_rows = s16.load_jsonl(args.mer_s06_path)
    social_index = s16.index_by_sample_id(social_rows, "Social-IQ S06")
    mer_index = s16.index_by_sample_id(mer_rows, "MER24 S06")
    return ORIGINAL_PREPARE(all_samples, social_index, mer_index, "task_lora")


def preflight(args):
    for path in (args.sample_path, args.social_s06_path, args.mer_s06_path, args.model_path):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    base = load_base(args)
    missing = [x["sample_id"] for x in base if not Path(x["video_path"]).is_file()]
    if missing:
        raise RuntimeError(f"missing {len(missing)} videos; first={missing[:5]}")
    counts = Counter(x["dataset_name"] for x in base)
    target = 2 if args.smoke else TARGET_PRESENTATIONS
    print("S31M STEP-MATCHED TASK-LORA CPU PREFLIGHT")
    print("=" * 100)
    print("Unique base task samples:", len(base))
    print("Base datasets:", dict(counts))
    print("Target presentations:", target)
    print("Gradient accumulation:", s17.GRADIENT_ACCUMULATION_STEPS)
    print("Expected optimizer steps:", math.ceil(target / s17.GRADIENT_ACCUMULATION_STEPS))
    print("Graph input used: NO")
    print("Final test loaded: NO")
    print("Benchmark task answers used for training: YES")
    print("Benchmark final-test answers used: NO")
    print("Model loaded: NO")
    print("FINAL_AUDIT: PASS")


def main(args):
    if args.preflight_only:
        preflight(args)
        return

    target = 2 if args.smoke else TARGET_PRESENTATIONS
    output_root = (
        args.output_root.parent / (args.output_root.name + "_smoke")
        if args.smoke else args.output_root
    )
    protocol = {
        "schema_version": "s31m_step_matched_task_lora_v1",
        "condition": "task_lora",
        "seed": s17.SEED,
        "unique_base_task_samples": 2887,
        "target_presentations": target,
        "gradient_accumulation_steps": s17.GRADIENT_ACCUMULATION_STEPS,
        "expected_optimizer_steps": math.ceil(target / s17.GRADIENT_ACCUMULATION_STEPS),
        "matched_to_s31l_presentations": not args.smoke,
        "s31l_formal_presentations": TARGET_PRESENTATIONS,
        "s31l_formal_optimizer_steps": EXPECTED_OPTIMIZER_STEPS,
        "graph_input_used": False,
        "benchmark_task_answers_used_for_training": True,
        "benchmark_final_test_loaded": False,
        "input_hashes": {
            "sample_path": sha256(args.sample_path),
            "social_s06": sha256(args.social_s06_path),
            "mer_s06": sha256(args.mer_s06_path),
        },
    }
    atomic_json(output_root / "s31m_protocol_extension.json", protocol)

    s17.prepare_formal_samples = make_scheduler(target)
    delegated = argparse.Namespace(
        condition="task_lora",
        model_path=args.model_path,
        sample_path=args.sample_path,
        social_s06_path=args.social_s06_path,
        mer_s06_path=args.mer_s06_path,
        output_root=output_root,
        minimum_free_gib=args.minimum_free_gib,
    )
    s17.train(delegated)


if __name__ == "__main__":
    defaults = s17_default_args()
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=defaults.model_path)
    p.add_argument("--sample_path", type=Path, default=defaults.sample_path)
    p.add_argument("--social_s06_path", type=Path, default=defaults.social_s06_path)
    p.add_argument("--mer_s06_path", type=Path, default=defaults.mer_s06_path)
    p.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--minimum_free_gib", type=float, default=35.0)
    p.add_argument("--preflight_only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
