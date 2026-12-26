#!/usr/bin/env python3
"""One-epoch joint training initialized from the frozen Task-LoRA."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import Qwen2_5OmniThinkerForConditionalGeneration

ROOT = _thg.ROOT
TRAINING = ROOT / "scripts/training"
sys.path.insert(0, str(TRAINING))

import S16_train_qwen25omni_graph_lora_smoke as s16
import S25_train_qwen25omni_verified_graph_sft_lora as s25
import S31L_train_positive_graph_sft_lora as s31l

DEFAULT_MODEL = _thg.OMNI
DEFAULT_DATA = (
    ROOT / "outputs/training/"
    "s31x_task_initialized_joint_graph_dataset_v2"
)
DEFAULT_TASK_ADAPTER = (
    ROOT / "outputs/training/"
    "s31m_step_matched_task_lora_v1/task_lora/adapter"
)
DEFAULT_OUTPUT = (
    ROOT / "outputs/training/"
    "s31y_task_initialized_joint_graph_lora_v1"
)

EXPECTED_KINDS = {
    "task_qa_graph_dropout": 1155,
    "task_qa_matched_graph": 866,
    "verified_graph_qa": 578,
    "graph_matching_matched": 144,
    "graph_matching_mismatched": 144,
}
LR = 1e-5

ORIGINAL_BUILD_USER_TEXT = s16.build_user_text


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_adapter(adapter):
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter / name).is_file():
            raise FileNotFoundError(adapter / name)


def validate_and_prepare(root):
    protocol_path = root / "s31x_protocol_and_freeze.json"
    train_path = root / "s31x_train.jsonl"
    dev_path = root / "s31x_development.jsonl"

    for path in (protocol_path, train_path, dev_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "PASS":
        raise RuntimeError("S31X freeze did not pass")
    if protocol.get("schema_version") != "s31x_v2":
        raise RuntimeError("Expected isolated S31X v2")
    if protocol.get("donor_development_video_overlap") != 0:
        raise RuntimeError("Donor/development isolation failed")
    if protocol.get("intentbench_final_test_loaded") is not False:
        raise RuntimeError("Final-test isolation failed")
    if (
        protocol.get("intentbench_final_test_answers_loaded")
        is not False
    ):
        raise RuntimeError("Final-test answer isolation failed")

    products = protocol["products"]
    for label, path in (
        ("train", train_path),
        ("development", dev_path),
    ):
        if products[label]["sha256"] != file_hash(path):
            raise RuntimeError(f"S31X {label} hash mismatch")

    raw_train = load_jsonl(train_path)
    raw_dev = load_jsonl(dev_path)

    if len(raw_train) != 2887:
        raise RuntimeError(
            f"Expected 2887 train rows, got {len(raw_train)}"
        )
    if len(raw_dev) != protocol["development_rows"]:
        raise RuntimeError("Development count mismatch")

    counts = Counter(row["sample_kind"] for row in raw_train)
    if dict(counts) != EXPECTED_KINDS:
        raise RuntimeError(
            f"Unexpected training kinds: {dict(counts)}"
        )

    def prepare(row):
        required = (
            "sample_id", "dataset_name", "problem", "options",
            "video_path", "target_answer", "graph_text",
            "sample_kind", "task_type", "video_key",
        )
        missing = [key for key in required if key not in row]
        if missing:
            raise RuntimeError(
                f"{row.get('sample_id')} missing {missing}"
            )

        video = Path(row["video_path"])
        if not video.is_file():
            raise FileNotFoundError(video)

        answer = str(row["target_answer"]).strip()
        graph = str(row["graph_text"])
        if not answer:
            raise RuntimeError(
                f"Empty target: {row['sample_id']}"
            )
        if row["sample_kind"] == "task_qa_graph_dropout":
            if graph.strip():
                raise RuntimeError(
                    f"Dropout sample has graph: {row['sample_id']}"
                )
        elif not graph.strip():
            raise RuntimeError(
                f"Missing graph: {row['sample_id']}"
            )

        return {
            "sample_id": str(row["sample_id"]),
            "dataset_name": str(row["dataset_name"]),
            "problem": str(row["problem"]),
            "options": [str(x) for x in row["options"]],
            "video_path": str(video),
            "target_answer": answer,
            "graph_text": graph,
            "sample_kind": str(row["sample_kind"]),
            "task_type": str(row["task_type"]),
            "video_key": str(row["video_key"]),
        }

    train = [prepare(row) for row in raw_train]
    development = [prepare(row) for row in raw_dev]

    for label, rows in (
        ("train", train),
        ("development", development),
    ):
        ids = [row["sample_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"Duplicate {label} sample IDs")

    train_videos = {row["video_path"] for row in train}
    dev_videos = {row["video_path"] for row in development}
    if train_videos & dev_videos:
        raise RuntimeError("Train/development video overlap")

    return (
        protocol_path,
        train_path,
        dev_path,
        train,
        development,
    )


def smoke_subset(rows, split):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_kind"]].append(row)

    kinds = (
        tuple(EXPECTED_KINDS)
        if split == "train"
        else ("task_qa_development",)
    )
    selected = []
    for kind in kinds:
        candidates = sorted(
            grouped[kind],
            key=lambda row: hashlib.sha256(
                f"S31Y|{split}|{row['sample_id']}".encode()
            ).hexdigest(),
        )
        if not candidates:
            raise RuntimeError(
                f"No smoke candidate for {split}/{kind}"
            )
        selected.append(candidates[0])
    return selected


def joint_prompt(sample, graph_text):
    if sample["sample_kind"] == "verified_graph_qa":
        return s31l.build_open_text_prompt(
            sample, graph_text
        )
    return ORIGINAL_BUILD_USER_TEXT(
        sample, graph_text
    )


def make_model_loader(task_adapter):
    check_adapter(task_adapter)

    def load_model(model_path):
        base = (
            Qwen2_5OmniThinkerForConditionalGeneration
            .from_pretrained(
                str(model_path),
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
        del task_model

        language_targets = [
            name
            for name, _ in merged.named_modules()
            if (
                name.endswith((
                    ".q_proj", ".k_proj",
                    ".v_proj", ".o_proj",
                ))
                and ".layers." in name
                and "visual" not in name.lower()
                and "vision" not in name.lower()
                and "audio" not in name.lower()
            )
        ]
        if len(language_targets) != 112:
            raise RuntimeError(
                "Expected 112 language projections, "
                f"found {len(language_targets)}"
            )

        config = LoraConfig(
            r=s16.LORA_RANK,
            lora_alpha=s16.LORA_ALPHA,
            lora_dropout=s16.LORA_DROPOUT,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=language_targets,
        )
        model = get_peft_model(merged, config)
        model.config.use_cache = False

        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False
            }
        )
        model.enable_input_require_grads()

        wrong = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and (
                "lora_" not in name.lower()
                or any(
                    word in name.lower()
                    for word in ("visual", "vision", "audio")
                )
            )
        ]
        if wrong:
            raise RuntimeError(
                f"Unexpected trainable parameters: {wrong[:5]}"
            )

        model.print_trainable_parameters()
        print("Task-LoRA merged before joint training: YES")
        print("Visual/audio encoders trainable: NO")
        return model

    return load_model


def main(args):
    check_adapter(args.task_adapter)

    s25.validate_and_prepare = validate_and_prepare
    s25.smoke_subset = smoke_subset
    s16.build_user_text = joint_prompt
    s16.load_graph_lora_model = make_model_loader(
        args.task_adapter
    )
    s25.FORMAL_EPOCHS = 1
    s25.LEARNING_RATE = LR

    if args.preflight_only:
        _, _, _, train, dev = validate_and_prepare(
            args.data_root
        )
        print("S31Y TASK-INITIALIZED JOINT TRAINING PREFLIGHT")
        print("=" * 100)
        print("Train / development:", len(train), "/", len(dev))
        print(
            "Kinds:",
            dict(Counter(
                row["sample_kind"] for row in train
            )),
        )
        print("Learning rate:", LR)
        print(
            "Expected steps:",
            math.ceil(
                len(train)
                / s25.GRADIENT_ACCUMULATION_STEPS
            ),
        )
        print("Task adapter:", args.task_adapter)
        print("Development independent of Task-LoRA: NO")
        print("Final test loaded: NO")
        print("Model loaded: NO")
        print("FINAL_AUDIT: PASS")
        return

    output = (
        args.output_dir.parent
        / (args.output_dir.name + "_smoke")
        if args.smoke
        else args.output_dir
    )
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(
            f"Output directory is not empty: {output}"
        )

    delegated = argparse.Namespace(
        model_path=args.model_path,
        s24_root=args.data_root,
        output_dir=args.output_dir,
        minimum_free_gib=args.minimum_free_gib,
        preflight_only=False,
        smoke=args.smoke,
    )
    s25.train(delegated)

    provenance = {
        "schema_version": "s31y_task_initialized_v1",
        "base_model": str(args.model_path.resolve()),
        "task_adapter": str(args.task_adapter.resolve()),
        "task_adapter_config_sha256": file_hash(
            args.task_adapter / "adapter_config.json"
        ),
        "task_adapter_weights_sha256": file_hash(
            args.task_adapter / "adapter_model.safetensors"
        ),
        "joint_adapter_is_delta_on_merged_task_model": True,
        "load_order": (
            "base -> merge Task-LoRA -> "
            "load S31Y joint adapter"
        ),
        "development_independent_of_task_lora": False,
        "final_test_loaded": False,
    }
    path = output / "task_initialization_provenance.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(provenance, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path", type=Path, default=DEFAULT_MODEL
    )
    parser.add_argument(
        "--data_root", type=Path, default=DEFAULT_DATA
    )
    parser.add_argument(
        "--task_adapter",
        type=Path,
        default=DEFAULT_TASK_ADAPTER,
    )
    parser.add_argument(
        "--output_dir", type=Path, default=DEFAULT_OUTPUT
    )
    parser.add_argument(
        "--minimum_free_gib", type=float, default=35.0
    )
    parser.add_argument(
        "--preflight_only", action="store_true"
    )
    parser.add_argument(
        "--smoke", action="store_true"
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
