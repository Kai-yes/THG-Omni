#!/usr/bin/env python3
"""Build isolated train-only joint task/graph data without overwriting S31X v1."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = _thg.ROOT
TRAINING = ROOT / "scripts/training"
sys.path.insert(0, str(TRAINING))

import S16_train_qwen25omni_graph_lora_smoke as s16
import S17_train_qwen25omni_matched_lora as s17

SEED = 42
MAX_GRAPH_CHARACTERS = 8000

COUNTS = {
    "task_qa_graph_dropout": 1155,
    "task_qa_matched_graph": 866,
    "verified_graph_qa": 578,
    "graph_matching_matched": 144,
    "graph_matching_mismatched": 144,
}

DEFAULT_OUTPUT = (
    ROOT
    / "outputs/training/"
      "s31x_task_initialized_joint_graph_dataset_v2"
)


def digest(*parts):
    return hashlib.sha256(
        "|".join(map(str, parts)).encode("utf-8")
    ).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def video_path(value):
    return str(Path(value).resolve())


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def choose(rows, count, salt):
    ordered = sorted(
        rows,
        key=lambda row: digest("S31X_V2", salt, row["sample_id"]),
    )
    if len(ordered) < count:
        raise RuntimeError(
            f"{salt}: requested {count}, available {len(ordered)}"
        )
    return ordered[:count]


def dataset_of_task(sample):
    name = str(sample["dataset_name"]).lower()
    if name not in {"social_iq", "mer24"}:
        raise RuntimeError(f"Unexpected task dataset: {name}")
    return name


def task_record(sample, kind, graph_text):
    path = video_path(sample["video_path"])
    return {
        "sample_id": f"s31x_v2:{kind}:{sample['sample_id']}",
        "base_sample_id": str(sample["sample_id"]),
        "dataset_name": dataset_of_task(sample),
        "problem": str(sample["problem"]),
        "options": [str(x) for x in sample["options"]],
        "video_path": path,
        "target_answer": str(sample["target_answer"]),
        "graph_text": graph_text,
        "sample_kind": kind,
        "task_type": "benchmark_task_qa",
        "video_key": "train:" + digest(path)[:20],
    }


def graph_text_by_video(graph_rows):
    grouped = defaultdict(set)

    for row in graph_rows:
        if row.get("benchmark_ground_truth_used") is not False:
            raise RuntimeError("S31I benchmark GT flag violation")

        text = str(row.get("graph_text") or "").strip()
        if not text:
            raise RuntimeError(
                f"Empty S31I graph: {row.get('sample_id')}"
            )

        grouped[video_path(row["video_path"])].add(text)

    output = {}
    for path, texts in grouped.items():
        combined = "\n".join(sorted(texts))
        if len(combined) > MAX_GRAPH_CHARACTERS:
            combined = combined[:MAX_GRAPH_CHARACTERS] + "\n[TRUNCATED]"

        output[path] = (
            "Auxiliary structured visual evidence:\n" + combined
        )

    return output


def main(args):
    s31i_protocol_path = (
        args.s31i_root / "s31i_protocol_and_freeze.json"
    )
    graph_path = args.s31i_root / "s31i_train.jsonl"

    inputs = (
        args.sample_path,
        args.social_s06_path,
        args.mer_s06_path,
        s31i_protocol_path,
        graph_path,
    )
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)

    s31i_protocol = json.loads(
        s31i_protocol_path.read_text(encoding="utf-8")
    )
    if s31i_protocol.get("status") != "PASS":
        raise RuntimeError("S31I frozen status is not PASS")
    if s31i_protocol.get("benchmark_ground_truth_used") is not False:
        raise RuntimeError("S31I benchmark GT flag violation")
    if (
        s31i_protocol.get("products", {})
        .get("train", {})
        .get("sha256")
        != sha256(graph_path)
    ):
        raise RuntimeError("S31I train file hash mismatch")

    social_index = s16.index_by_sample_id(
        s16.load_jsonl(args.social_s06_path),
        "Social-IQ S06",
    )
    mer_index = s16.index_by_sample_id(
        s16.load_jsonl(args.mer_s06_path),
        "MER24 S06",
    )
    task_rows = s17.prepare_formal_samples(
        s16.load_json(args.sample_path),
        social_index,
        mer_index,
        "task_lora",
    )
    if len(task_rows) != 2887:
        raise RuntimeError(
            f"Expected 2887 task rows, got {len(task_rows)}"
        )

    graph_rows = load_jsonl(graph_path)
    if len(graph_rows) != 7339:
        raise RuntimeError(
            f"Expected 7339 graph rows, got {len(graph_rows)}"
        )

    graphs = graph_text_by_video(graph_rows)

    joined_videos = {
        video_path(row["video_path"])
        for row in task_rows
        if video_path(row["video_path"]) in graphs
    }

    dev_videos = set(
        sorted(
            joined_videos,
            key=lambda path: digest("S31X_V2_DEV", path),
        )[:60]
    )
    if len(dev_videos) != 60:
        raise RuntimeError("Cannot select 60 development videos")

    task_train = [
        row for row in task_rows
        if video_path(row["video_path"]) not in dev_videos
    ]
    task_dev = [
        row for row in task_rows
        if video_path(row["video_path"]) in dev_videos
    ]

    matched_task_train = [
        row for row in task_train
        if video_path(row["video_path"]) in graphs
    ]

    graph_qa_train = [
        row for row in graph_rows
        if video_path(row["video_path"]) not in dev_videos
    ]

    # Critical isolation: donor graphs may come only from task TRAIN videos.
    donor_videos = defaultdict(list)
    for row in matched_task_train:
        dataset = dataset_of_task(row)
        path = video_path(row["video_path"])
        donor_videos[dataset].append(path)

    for dataset, paths in donor_videos.items():
        donor_videos[dataset] = sorted(set(paths))
        if len(donor_videos[dataset]) < 2:
            raise RuntimeError(
                f"Not enough donor videos in {dataset}"
            )

    train = []

    for sample in choose(
        task_train,
        COUNTS["task_qa_graph_dropout"],
        "NO_GRAPH",
    ):
        train.append(
            task_record(sample, "task_qa_graph_dropout", "")
        )

    for sample in choose(
        matched_task_train,
        COUNTS["task_qa_matched_graph"],
        "MATCHED_GRAPH",
    ):
        source_video = video_path(sample["video_path"])
        row = task_record(
            sample,
            "task_qa_matched_graph",
            graphs[source_video],
        )
        row["graph_source_video_hash"] = digest(source_video)
        train.append(row)

    for row in choose(
        graph_qa_train,
        COUNTS["verified_graph_qa"],
        "VERIFIED_GRAPH_QA",
    ):
        source_video = video_path(row["video_path"])
        train.append({
            "sample_id": (
                "s31x_v2:verified_graph_qa:"
                + str(row["sample_id"])
            ),
            "base_sample_id": str(row["sample_id"]),
            "dataset_name": str(
                row.get("source_dataset") or "graph_sft"
            ),
            "problem": str(row["problem"]),
            "options": [str(x) for x in row.get("options", [])],
            "video_path": source_video,
            "target_answer": str(row["target_answer"]),
            "graph_text": (
                "Auxiliary structured visual evidence:\n"
                + str(row["graph_text"]).strip()
            ),
            "sample_kind": "verified_graph_qa",
            "task_type": str(row["task_type"]),
            "video_key": str(row["video_key"]),
            "graph_source_video_hash": digest(source_video),
        })

    match_sources = choose(
        matched_task_train,
        COUNTS["graph_matching_matched"]
        + COUNTS["graph_matching_mismatched"],
        "GRAPH_MATCHING",
    )

    for index, sample in enumerate(match_sources):
        source_video = video_path(sample["video_path"])
        dataset = dataset_of_task(sample)
        matched = index % 2 == 0

        if matched:
            supplied_video = source_video
        else:
            candidates = donor_videos[dataset]
            donor_index = int(
                digest(
                    "S31X_V2_NEGATIVE",
                    sample["sample_id"],
                ),
                16,
            ) % len(candidates)

            supplied_video = candidates[donor_index]
            if supplied_video == source_video:
                supplied_video = candidates[
                    (donor_index + 1) % len(candidates)
                ]

        record = task_record(
            sample,
            (
                "graph_matching_matched"
                if matched else
                "graph_matching_mismatched"
            ),
            graphs[supplied_video],
        )
        record["sample_id"] = (
            f"s31x_v2:matching:{index:04d}:"
            f"{sample['sample_id']}"
        )
        record["problem"] = (
            "Does the auxiliary structured visual evidence "
            "correspond to the supplied video?"
        )
        record["options"] = ["MATCHED", "MISMATCHED"]
        record["target_answer"] = "A" if matched else "B"
        record["task_type"] = "graph_video_matching"
        record["graph_source_video_hash"] = digest(supplied_video)
        train.append(record)

    if len(train) != 2887:
        raise RuntimeError(
            f"Expected 2887 train rows, got {len(train)}"
        )

    random.Random(SEED).shuffle(train)

    development = []
    for sample in sorted(
        task_dev,
        key=lambda row: digest(
            "S31X_V2_DEV_ROW",
            row["sample_id"],
        ),
    ):
        source_video = video_path(sample["video_path"])
        row = task_record(
            sample,
            "task_qa_development",
            graphs[source_video],
        )
        row["split"] = "development"
        row["graph_source_video_hash"] = digest(source_video)
        development.append(row)

    train_video_set = {
        row["video_path"] for row in train
    }
    dev_video_set = {
        row["video_path"] for row in development
    }
    donor_video_set = {
        path
        for paths in donor_videos.values()
        for path in paths
    }

    if train_video_set & dev_video_set:
        raise RuntimeError("Train/development video overlap")
    if donor_video_set & dev_video_set:
        raise RuntimeError("Donor/development video overlap")

    train_ids = [row["sample_id"] for row in train]
    dev_ids = [row["sample_id"] for row in development]
    if len(train_ids) != len(set(train_ids)):
        raise RuntimeError("Duplicate train IDs")
    if len(dev_ids) != len(set(dev_ids)):
        raise RuntimeError("Duplicate development IDs")

    counts = Counter(row["sample_kind"] for row in train)
    if dict(counts) != COUNTS:
        raise RuntimeError(
            f"Train kind mismatch: {dict(counts)}"
        )

    for row in train:
        if (
            row["sample_kind"] == "graph_matching_mismatched"
            and row["graph_source_video_hash"]
            == digest(row["video_path"])
        ):
            raise RuntimeError(
                f"False mismatched label: {row['sample_id']}"
            )

    print("S31X V2 ISOLATED JOINT GRAPH DATASET")
    print("=" * 100)
    print("Train rows:", len(train))
    print("Train kinds:", dict(counts))
    print("Development rows:", len(development))
    print("Development videos:", len(dev_video_set))
    print(
        "Train/development video overlap:",
        len(train_video_set & dev_video_set),
    )
    print(
        "Donor/development video overlap:",
        len(donor_video_set & dev_video_set),
    )
    print("Final-test files loaded: NO")
    print("Model loaded: NO")

    if args.preflight_only:
        print("Files written: NO")
        print("FINAL_AUDIT: PASS")
        return

    if args.output_root.exists() and any(
        args.output_root.iterdir()
    ):
        raise RuntimeError(
            f"Output directory is not empty: {args.output_root}"
        )

    args.output_root.mkdir(parents=True, exist_ok=True)
    train_path = args.output_root / "s31x_train.jsonl"
    dev_path = args.output_root / "s31x_development.jsonl"
    protocol_path = (
        args.output_root / "s31x_protocol_and_freeze.json"
    )

    write_jsonl(train_path, train)
    write_jsonl(dev_path, development)

    write_json(protocol_path, {
        "schema_version": "s31x_v2",
        "status": "PASS",
        "seed": SEED,
        "train_rows": len(train),
        "development_rows": len(development),
        "development_video_count": len(dev_video_set),
        "train_development_video_overlap": 0,
        "donor_development_video_overlap": 0,
        "train_kinds": dict(counts),
        "task_lora_saw_development_qa_during_previous_training": True,
        "development_use": (
            "diagnostic_only_not_independent_model_selection"
        ),
        "intentbench_final_test_loaded": False,
        "intentbench_final_test_answers_loaded": False,
        "products": {
            "train": {
                "path": str(train_path),
                "sha256": sha256(train_path),
            },
            "development": {
                "path": str(dev_path),
                "sha256": sha256(dev_path),
            },
        },
        "input_hashes": {
            "all_samples": sha256(args.sample_path),
            "social_s06": sha256(args.social_s06_path),
            "mer_s06": sha256(args.mer_s06_path),
            "s31i_protocol": sha256(s31i_protocol_path),
            "s31i_train": sha256(graph_path),
        },
    })

    print("Train output:", train_path)
    print("Development output:", dev_path)
    print("Protocol:", protocol_path)
    print("FINAL_AUDIT: PASS")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample_path",
        type=Path,
        default=ROOT / "outputs/sample_lists/all_samples.json",
    )
    parser.add_argument(
        "--social_s06_path",
        type=Path,
        default=(
            ROOT
            / "outputs/social_iq/s06_structured_evidence/"
              "social_iq_s06_structured_evidence.jsonl"
        ),
    )
    parser.add_argument(
        "--mer_s06_path",
        type=Path,
        default=(
            ROOT
            / "outputs/mer24/"
              "s06_v2_emotion_aware_structured_evidence/"
              "mer24_s06_v2_emotion_aware_structured_evidence.jsonl"
        ),
    )
    parser.add_argument(
        "--s31i_root",
        type=Path,
        default=(
            ROOT
            / "outputs/training/"
              "s31i_positive_graph_sft_dataset_v1"
        ),
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    parser.add_argument(
        "--preflight_only",
        action="store_true",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
