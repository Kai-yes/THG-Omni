#!/usr/bin/env python3
"""IntentBench inference with base -> merged Task-LoRA -> S31Y LoRA."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import Qwen2_5OmniThinkerForConditionalGeneration

ROOT = _thg.ROOT
SCRIPT_DIR = ROOT / "scripts/intentbench"
sys.path.insert(0, str(SCRIPT_DIR))

import S31T2_run_graph_sft_with_graph_inference as s31t2

# S31R stores the predicted semantic graph in this field.
# S31T2's default formatter reads only geometric scene_graph fields.
def build_full_graph_text(graph_row):
    value = graph_row.get("structured_evidence_text")
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("Missing structured_evidence_text")
    return "Auxiliary structured visual evidence:\\n" + value.strip()

s31t2.build_graph_text = build_full_graph_text

TRAINING_ROOT = (
    ROOT / "outputs/training/"
    "s31y_task_initialized_joint_graph_lora_v1"
)
CORRECT_GRAPH_ROOT = (
    ROOT / "outputs/intentbench/"
    "s31r_predicted_graph_v1"
)
SHUFFLED_GRAPH_ROOT = (
    ROOT / "outputs/intentbench/"
    "s31v_shuffled_graph_v1"
)
OUTPUT_ROOT = (
    ROOT / "outputs/intentbench/"
    "s31ac_full_predicted_graph_inference_v1"
)
MODEL_PATH = _thg.OMNI


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--graph_condition",
        required=True,
        choices=("correct_graph", "shuffled_graph"),
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=MODEL_PATH,
    )
    parser.add_argument(
        "--training_root",
        type=Path,
        default=TRAINING_ROOT,
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=OUTPUT_ROOT,
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--preflight_only",
        action="store_true",
    )
    return parser.parse_args()


def main(args):
    summary_path = args.training_root / "summary.json"
    provenance_path = (
        args.training_root
        / "task_initialization_provenance.json"
    )
    for path in (summary_path, provenance_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )
    provenance = json.loads(
        provenance_path.read_text(encoding="utf-8")
    )
    if summary.get("status") != "PASS":
        raise RuntimeError("S31Y training status is not PASS")
    if (
        provenance.get(
            "joint_adapter_is_delta_on_merged_task_model"
        )
        is not True
    ):
        raise RuntimeError("S31Y initialization mismatch")
    if (
        Path(provenance["base_model"]).resolve()
        != args.model_path.resolve()
    ):
        raise RuntimeError("Inference base differs from training")

    task_adapter = Path(provenance["task_adapter"])
    joint_adapter = Path(summary["best_adapter"])
    for directory in (task_adapter, joint_adapter):
        for name in (
            "adapter_config.json",
            "adapter_model.safetensors",
        ):
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)

    if (
        sha256(task_adapter / "adapter_config.json")
        != provenance["task_adapter_config_sha256"]
        or sha256(task_adapter / "adapter_model.safetensors")
        != provenance["task_adapter_weights_sha256"]
    ):
        raise RuntimeError("Task adapter changed after S31Y")

    graph_root = (
        CORRECT_GRAPH_ROOT
        if args.graph_condition == "correct_graph"
        else SHUFFLED_GRAPH_ROOT
    )
    correct_files = {
        p.name: p for p in (CORRECT_GRAPH_ROOT / "graphs").glob("*.json")
    }
    shuffled_files = {
        p.name: p for p in (SHUFFLED_GRAPH_ROOT / "graphs").glob("*.json")
    }
    if len(correct_files) != 2688 or set(correct_files) != set(shuffled_files):
        raise RuntimeError("Correct/shuffled graph file sets differ")
    changed = 0
    for filename in correct_files:
        correct_text = build_full_graph_text(json.loads(
            correct_files[filename].read_text(encoding="utf-8")
        ))
        shuffled_text = build_full_graph_text(json.loads(
            shuffled_files[filename].read_text(encoding="utf-8")
        ))
        changed += correct_text != shuffled_text
    print(f"Different actual graph_text inputs: {changed} / 2688")
    if changed != 2688:
        raise RuntimeError("Shuffled input check failed")

    audit = graph_root / "s19_exclusion_aware_audit.json"
    if not audit.is_file():
        raise FileNotFoundError(audit)

    suffix = (
        "2688"
        if args.max_samples is None
        else str(args.max_samples)
    )
    output_path = (
        args.output_root
        / ("formal_v1" if args.max_samples is None else "smoke")
        / f"s31y_{args.graph_condition}_{suffix}.json"
    )
    record_path = output_path.with_name(
        output_path.stem + "_run_protocol.json"
    )

    run_record = {
        "schema_version": "s31ac_full_predicted_graph_v1",
        "graph_input_field": "structured_evidence_text",
        "graph_condition": args.graph_condition,
        "s31t2_internal_condition": "graph_sft_with_graph",
        "graph_root": str(graph_root.resolve()),
        "graph_audit_sha256": sha256(audit),
        "base_model": str(args.model_path.resolve()),
        "task_adapter": str(task_adapter.resolve()),
        "task_adapter_config_sha256": sha256(
            task_adapter / "adapter_config.json"
        ),
        "task_adapter_weights_sha256": sha256(
            task_adapter / "adapter_model.safetensors"
        ),
        "joint_adapter": str(joint_adapter.resolve()),
        "joint_adapter_config_sha256": sha256(
            joint_adapter / "adapter_config.json"
        ),
        "joint_adapter_weights_sha256": sha256(
            joint_adapter / "adapter_model.safetensors"
        ),
        "model_load_order": (
            "base -> merge Task-LoRA -> "
            "load S31Y joint adapter"
        ),
        "ground_truth_used_for_inference": False,
        "historical_predictions_used_for_inference": False,
    }

    if record_path.exists():
        recorded = json.loads(
            record_path.read_text(encoding="utf-8")
        )
        if recorded != run_record:
            raise RuntimeError(
                "Existing output protocol differs; refusing resume"
            )

    # S31T2 already implements frozen S18 sample selection,
    # multimodal processing, generation, parsing and safe resume.
    # Its internal graph condition is used for both graph roots.
    argv = [
        "S31T2_run_graph_sft_with_graph_inference.py",
        "--condition", "graph_sft_with_graph",
        "--model_path", str(args.model_path),
        "--graph_root", str(graph_root),
        "--graph_adapter", str(joint_adapter),
        "--output_path", str(output_path),
    ]
    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise RuntimeError("--max_samples must be positive")
        argv += ["--max_samples", str(args.max_samples)]
    if args.preflight_only:
        argv += ["--preflight_only"]

    previous_argv = sys.argv
    try:
        sys.argv = argv
        delegated = s31t2.parse_args()
    finally:
        sys.argv = previous_argv

    if args.preflight_only:
        s31t2.main(delegated)
        print("Graph condition:", args.graph_condition)
        print("Task adapter merged: model not loaded in preflight")
        return

    if not record_path.exists():
        atomic_json(record_path, run_record)

    def load_joint_model(model_args):
        base = (
            Qwen2_5OmniThinkerForConditionalGeneration
            .from_pretrained(
                str(model_args.model_path),
                torch_dtype=torch.bfloat16,
                device_map="cuda",
                attn_implementation="sdpa",
                local_files_only=True,
            )
        )
        task_model = PeftModel.from_pretrained(
            base,
            str(task_adapter),
            is_trainable=False,
        )
        merged = task_model.merge_and_unload(
            safe_merge=True
        )
        model = PeftModel.from_pretrained(
            merged,
            str(joint_adapter),
            is_trainable=False,
        )
        model.eval()
        print(
            "Model loaded: base -> merged Task-LoRA "
            "-> S31Y adapter"
        )
        return model, joint_adapter

    s31t2.load_model = load_joint_model
    s31t2.main(delegated)

    if not output_path.is_file():
        raise RuntimeError("Prediction output missing")
    print("S31AA condition:", args.graph_condition)
    print("S31AA prediction SHA256:", sha256(output_path))
    print("S31AA protocol:", record_path)
    print("GT used: NO")
    print("FINAL_AUDIT: PASS")


if __name__ == "__main__":
    main(parse_args())
