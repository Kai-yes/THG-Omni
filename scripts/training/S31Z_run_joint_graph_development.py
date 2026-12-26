#!/usr/bin/env python3
"""Three-way S31Y development inference; never loads IntentBench final test."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from qwen_omni_utils import process_mm_info
from transformers import (
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)

ROOT = _thg.ROOT
sys.path.insert(0, str(ROOT / "scripts/training"))

import S16_train_qwen25omni_graph_lora_smoke as s16

DATA = (
    ROOT / "outputs/training/"
    "s31x_task_initialized_joint_graph_dataset_v2"
)
TRAINING = (
    ROOT / "outputs/training/"
    "s31y_task_initialized_joint_graph_lora_v1"
)
OUTPUT = (
    ROOT / "outputs/training/"
    "s31z_joint_graph_development_v1"
)

CONDITIONS = (
    "correct_graph",
    "no_graph",
    "shuffled_graph",
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def stable_key(*parts):
    return text_hash("|".join(map(str, parts)))


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def load_inputs(args):
    protocol_path = DATA / "s31x_protocol_and_freeze.json"
    dev_path = DATA / "s31x_development.jsonl"
    summary_path = TRAINING / "summary.json"
    provenance_path = (
        TRAINING / "task_initialization_provenance.json"
    )

    for path in (
        protocol_path, dev_path,
        summary_path, provenance_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    protocol = json.loads(
        protocol_path.read_text(encoding="utf-8")
    )
    if (
        protocol.get("status") != "PASS"
        or protocol.get("schema_version") != "s31x_v2"
        or protocol.get("donor_development_video_overlap") != 0
    ):
        raise RuntimeError("S31X v2 isolation failed")
    if (
        protocol["products"]["development"]["sha256"]
        != sha256(dev_path)
    ):
        raise RuntimeError("Development file hash mismatch")

    with dev_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]

    if len(rows) != protocol["development_rows"]:
        raise RuntimeError("Development row count mismatch")

    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate development IDs")

    for row in rows:
        if not Path(row["video_path"]).is_file():
            raise FileNotFoundError(row["video_path"])
        if not str(row["graph_text"]).strip():
            raise RuntimeError(f"Empty graph: {row['sample_id']}")

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )
    provenance = json.loads(
        provenance_path.read_text(encoding="utf-8")
    )
    if summary.get("status") != "PASS":
        raise RuntimeError("S31Y training did not pass")
    if (
        provenance.get("joint_adapter_is_delta_on_merged_task_model")
        is not True
    ):
        raise RuntimeError("Wrong adapter initialization provenance")

    adapter = Path(summary["best_adapter"])
    task_adapter = Path(provenance["task_adapter"])
    for directory in (adapter, task_adapter):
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
        raise RuntimeError("Task-LoRA weights changed")

    if Path(provenance["base_model"]).resolve() != args.model_path.resolve():
        raise RuntimeError("Base model differs from S31Y training")

    return rows, protocol, adapter, task_adapter


def shuffled_source(rows):
    by_dataset = defaultdict(dict)
    for row in rows:
        by_dataset[row["dataset_name"]][
            row["video_path"]
        ] = row["graph_text"]

    output = {}
    for dataset, videos in by_dataset.items():
        ordered = sorted(
            videos,
            key=lambda video: stable_key(
                "S31Z_SHUFFLE", dataset, video
            ),
        )
        if len(ordered) < 2:
            raise RuntimeError(
                f"Need two development videos in {dataset}"
            )
        for index, video in enumerate(ordered):
            donor = ordered[(index + 1) % len(ordered)]
            if donor == video:
                raise RuntimeError("Shuffle did not change video")
            output[video] = (donor, videos[donor])
    return output


def graph_for(row, condition, donors):
    if condition == "correct_graph":
        return row["graph_text"], row["video_path"]
    if condition == "no_graph":
        return "", None
    if condition == "shuffled_graph":
        donor, graph = donors[row["video_path"]]
        return graph, donor
    raise RuntimeError(f"Invalid condition: {condition}")


def main(args):
    rows, protocol, adapter, task_adapter = load_inputs(args)
    donors = shuffled_source(rows)

    selected = rows[:args.max_samples] if args.max_samples else rows
    if not selected:
        raise RuntimeError("No selected samples")

    print("S31Z THREE-WAY JOINT GRAPH DEVELOPMENT")
    print("Condition:", args.condition)
    print("Selected / full:", len(selected), "/", len(rows))
    print("S31Y adapter:", adapter)
    print("Task-LoRA merged first: YES")
    print("Final test loaded: NO")
    print("Development independent of Task-LoRA: NO")

    if args.preflight_only:
        differing = sum(
            text_hash(row["graph_text"])
            != text_hash(donors[row["video_path"]][1])
            for row in rows
        )
        print("Changed shuffled graph texts:", differing)
        print("Model loaded: NO")
        print("FINAL_AUDIT: PASS")
        return

    free, _ = torch.cuda.mem_get_info()
    if free / 1024**3 < args.minimum_free_gib:
        raise RuntimeError("Insufficient free GPU memory")

    args.output_root.mkdir(parents=True, exist_ok=True)
    suffix = (
        f"smoke_{args.max_samples}"
        if args.max_samples
        else "formal"
    )
    output_path = (
        args.output_root
        / f"{args.condition}_{suffix}.json"
    )

    results = []
    if output_path.exists():
        results = json.loads(
            output_path.read_text(encoding="utf-8")
        )
        if not isinstance(results, list):
            raise RuntimeError("Existing output is not a list")
        if len(results) > len(selected):
            raise RuntimeError("Existing output is too long")

    for index, result in enumerate(results):
        row = selected[index]
        graph, donor = graph_for(
            row, args.condition, donors
        )
        if (
            result.get("sample_id") != row["sample_id"]
            or result.get("condition") != args.condition
            or result.get("graph_sha256")
            != (text_hash(graph) if graph else None)
            or result.get("graph_source_video_hash")
            != (text_hash(donor) if donor else None)
        ):
            raise RuntimeError(
                f"Resume mismatch at row {index + 1}"
            )

    processor = Qwen2_5OmniProcessor.from_pretrained(
        str(args.model_path),
        local_files_only=True,
    )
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
    task = PeftModel.from_pretrained(
        base, str(task_adapter), is_trainable=False
    )
    merged = task.merge_and_unload(safe_merge=True)
    model = PeftModel.from_pretrained(
        merged, str(adapter), is_trainable=False
    )
    model.eval()
    device = next(model.parameters()).device

    for index in range(len(results), len(selected)):
        row = selected[index]
        graph, donor = graph_for(
            row, args.condition, donors
        )
        sample = {
            "sample_id": row["sample_id"],
            "problem": row["problem"],
            "options": row["options"],
            "video_path": row["video_path"],
            "target_answer": "",
            "graph_text": graph,
        }

        messages, has_audio = s16.build_messages(
            sample, graph, include_answer=False
        )
        audios, images, videos = process_mm_info(
            messages, use_audio_in_video=False
        )
        prompt = processor.apply_chat_template(
            [messages],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(
            text=prompt,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        inputs = {
            key: (
                value.to(device)
                if torch.is_tensor(value)
                else value
            )
            for key, value in inputs.items()
        }
        for key, value in inputs.items():
            if (
                torch.is_tensor(value)
                and value.is_floating_point()
            ):
                inputs[key] = value.to(torch.bfloat16)

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )

        response_ids = generated[
            0, inputs["input_ids"].shape[1]:
        ]
        raw = processor.decode(
            response_ids,
            skip_special_tokens=True,
        ).strip()

        results.append({
            "sample_id": row["sample_id"],
            "condition": args.condition,
            "dataset_name": row["dataset_name"],
            "raw_output": raw,
            "audio_used": bool(has_audio),
            "graph_sha256": (
                text_hash(graph) if graph else None
            ),
            "graph_source_video_hash": (
                text_hash(donor) if donor else None
            ),
        })
        atomic_json(output_path, results)
        print(
            f"[{index + 1:04d}/{len(selected):04d}] "
            f"{args.condition} | "
            f"audio={'YES' if has_audio else 'NO'}",
            flush=True,
        )
        del messages, audios, images, videos
        del inputs, generated, response_ids
        gc.collect()
        torch.cuda.empty_cache()

    print("Rows:", len(results))
    print("Output:", output_path)
    print("Target answers loaded for scoring: NO")
    print("Final test loaded: NO")
    print("FINAL_AUDIT: PASS")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        choices=CONDITIONS,
        required=True,
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=_thg.OMNI,
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=OUTPUT,
    )
    parser.add_argument(
        "--minimum_free_gib",
        type=float,
        default=30.0,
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
