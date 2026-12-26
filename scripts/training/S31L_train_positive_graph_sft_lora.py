#!/usr/bin/env python3
"""Formal positive-only Graph-SFT LoRA training on the frozen S31I dataset."""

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

ROOT = _thg.ROOT
TRAINING = ROOT / "scripts/training"
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

import S16_train_qwen25omni_graph_lora_smoke as s16
import S25_train_qwen25omni_verified_graph_sft_lora as s25

DEFAULT_DATA = ROOT / "outputs/training/s31i_positive_graph_sft_dataset_v1"
DEFAULT_OUTPUT = ROOT / "outputs/training/s31l_positive_graph_sft_lora_v1"
EXPECTED_TRAIN = 7339
EXPECTED_DEV = 1146


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(row, split):
    required = (
        "sample_id", "split", "sample_kind", "task_type", "problem",
        "target_answer", "graph_text", "video_key", "video_path",
        "benchmark_ground_truth_used",
    )
    missing = [key for key in required if key not in row]
    if missing:
        raise RuntimeError(f"{row.get('sample_id')} missing {missing}")
    if row["split"] != split:
        raise RuntimeError(f"wrong split: {row['sample_id']}")
    if row["sample_kind"] not in {
        "deterministic_graph_qa", "verified_positive_semantic"
    }:
        raise RuntimeError(f"unexpected sample kind: {row['sample_kind']}")
    if row["benchmark_ground_truth_used"] is not False:
        raise RuntimeError(f"benchmark GT flag violation: {row['sample_id']}")
    target = str(row["target_answer"] or "").strip()
    graph = str(row["graph_text"] or "").strip()
    if not target or not graph:
        raise RuntimeError(f"empty target/graph: {row['sample_id']}")
    video = Path(str(row["video_path"]))
    return {
        "sample_id": str(row["sample_id"]),
        "dataset_name": str(row.get("source_dataset") or "graph_sft"),
        "problem": str(row["problem"]),
        "options": [str(x) for x in row.get("options", [])],
        "video_path": str(video),
        "target_answer": target,
        "graph_text": "Auxiliary structured visual evidence:\n" + graph,
        "sample_kind": row["sample_kind"],
        "task_type": str(row["task_type"]),
        "video_key": str(row["video_key"]),
    }


def validate_and_prepare(root):
    protocol_path = root / "s31i_protocol_and_freeze.json"
    train_path = root / "s31i_train.jsonl"
    dev_path = root / "s31i_development.jsonl"
    for path in (protocol_path, train_path, dev_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    protocol = load_json(protocol_path)
    if protocol.get("status") != "PASS":
        raise RuntimeError("S31I is not frozen with PASS status")
    if protocol.get("benchmark_ground_truth_used") is not False:
        raise RuntimeError("S31I benchmark GT flag violation")
    if protocol.get("negative_examples_constructed") is not False:
        raise RuntimeError("S31I contains constructed negatives")

    products = protocol.get("products", {})
    for name, path in (("train", train_path), ("development", dev_path)):
        expected = products.get(name, {}).get("sha256")
        if not expected or sha256(path) != expected:
            raise RuntimeError(f"S31I {name} hash mismatch")

    raw_train = load_jsonl(train_path)
    raw_dev = load_jsonl(dev_path)
    if len(raw_train) != EXPECTED_TRAIN or len(raw_dev) != EXPECTED_DEV:
        raise RuntimeError(
            f"expected {EXPECTED_TRAIN}/{EXPECTED_DEV}, "
            f"got {len(raw_train)}/{len(raw_dev)}"
        )
    train = [prepare(row, "train") for row in raw_train]
    dev = [prepare(row, "development") for row in raw_dev]

    for name, rows in (("train", train), ("development", dev)):
        ids = [row["sample_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"duplicate {name} sample IDs")
    overlap = {x["video_key"] for x in train} & {x["video_key"] for x in dev}
    if overlap:
        raise RuntimeError(f"train/development video leakage: {len(overlap)}")
    missing = [x["sample_id"] for x in train + dev if not Path(x["video_path"]).is_file()]
    if missing:
        raise RuntimeError(f"missing {len(missing)} videos; first={missing[:5]}")
    return protocol_path, train_path, dev_path, train, dev


def build_open_text_prompt(sample, graph_text):
    parts = [
        "Question:\n" + sample["problem"].strip(),
    ]
    if sample.get("options"):
        parts.append("Candidate responses:\n" + "\n".join(
            f"{index + 1}. {choice}"
            for index, choice in enumerate(sample["options"])
        ))
    parts.extend([
        graph_text,
        "Answer concisely using only evidence supported by the video and "
        "the structured graph. Return the answer text only.",
    ])
    return "\n\n".join(parts)


def smoke_subset(rows, split):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_kind"]].append(row)
    selected = []
    for kind in ("deterministic_graph_qa", "verified_positive_semantic"):
        candidates = sorted(
            grouped[kind],
            key=lambda x: hashlib.sha256(
                f"S31L_SMOKE|{split}|{x['sample_id']}".encode()
            ).hexdigest(),
        )
        if not candidates:
            raise RuntimeError(f"no smoke row for {split}/{kind}")
        selected.append(candidates[0])
    return selected


def main(args):
    # Reuse the audited S25 optimization/checkpoint loop, while replacing only
    # its obsolete S24 loader and multiple-choice prompt construction.
    s25.validate_and_prepare = validate_and_prepare
    s25.smoke_subset = smoke_subset
    s16.build_user_text = build_open_text_prompt
    s25.FORMAL_EPOCHS = args.epochs

    if args.preflight_only:
        protocol, train_path, dev_path, train, dev = validate_and_prepare(args.data_root)
        print("S31L POSITIVE GRAPH-SFT CPU PREFLIGHT")
        print("=" * 100)
        print("Train / development:", len(train), "/", len(dev))
        print("Train kinds:", dict(Counter(x["sample_kind"] for x in train)))
        print("Development kinds:", dict(Counter(x["sample_kind"] for x in dev)))
        print("Epochs:", args.epochs)
        print("Presentations:", len(train) * args.epochs)
        print("Expected optimizer steps:", math.ceil(len(train) / s25.GRADIENT_ACCUMULATION_STEPS) * args.epochs)
        print("Train/development video overlap: 0")
        print("Negative examples constructed: NO")
        print("Final test loaded: NO")
        print("Benchmark GT used: NO")
        print("Model loaded: NO")
        print("FINAL_AUDIT: PASS")
        return

    delegated = argparse.Namespace(
        model_path=args.model_path,
        s24_root=args.data_root,
        output_dir=args.output_dir,
        minimum_free_gib=args.minimum_free_gib,
        preflight_only=False,
        smoke=args.smoke,
    )
    s25.train(delegated)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=s16.DEFAULT_MODEL_PATH)
    p.add_argument("--data_root", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--minimum_free_gib", type=float, default=35.0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--preflight_only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be at least 1")
    main(args)
