#!/usr/bin/env python3
"""Build positive-only open-response Graph-SFT train/development datasets."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = _thg.ROOT
TRAIN = ROOT / "outputs/training/s31h_train_positive_verification_freeze_v1/s31h_train_verified_claims.json"
DEV = ROOT / "outputs/training/s31g_humanomniv2_positive_verification_v1/development_66_merged_verified/s31g_development_verified_judgments.json"
OLD_S24 = ROOT / "outputs/training/s24_verified_graph_sft_dataset_v1"
OUT = ROOT / "outputs/training/s31i_positive_graph_sft_dataset_v1"
TRAIN_MANIFEST = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1/s23b_train_annotation_manifest.jsonl"
DEV_MANIFEST = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1/s23b_development_annotation_manifest.jsonl"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def normalize_type(value):
    return {"intent_hypothese": "intent_hypothesis", "intent_hypotheses": "intent_hypothesis"}.get(str(value), str(value))


def semantic_question(kind):
    return {
        "visible_attribute": "Describe the verified visible attribute of the referenced person.",
        "emotion_segment": "Describe the verified observable emotional state in the indicated interval.",
        "action_segment": "Describe the verified action in the indicated interval.",
        "interaction": "Describe the verified interaction between the referenced participants.",
        "intent_hypothesis": "Describe the verified intent supported by the video evidence.",
    }.get(kind, "Describe the verified human-centric evidence.")


def graph_context(item):
    ann = item.get("annotation") if isinstance(item.get("annotation"), dict) else {}
    keep = {}
    for key in ("node_id", "subject_node_id", "object_node_id", "start_ratio", "end_ratio", "evidence_ratios", "core_label", "free_description", "confidence"):
        if key in ann and ann[key] is not None:
            keep[key] = ann[key]
    evidence = {
        "claim_type": normalize_type(item.get("claim_type")),
        "temporal_evidence": keep,
    }
    return json.dumps(evidence, ensure_ascii=False, sort_keys=True)


def semantic_rows(path, split, manifest_path):
    source = load(path)
    jobs = {str(x["annotation_job_id"]): x for x in load_jsonl(manifest_path)}
    rows = []
    seen = set()
    for parent in source:
        judgments = parent.get("judgments", []) if "judgments" in parent else [parent]
        if not parent.get("schema_valid", True):
            continue
        for item in judgments:
            if str(item.get("verdict", "")).lower() != "supported":
                continue
            cid = str(item.get("claim_id") or "").strip()
            statement = str(item.get("statement") or "").strip()
            if not cid or not statement or cid in seen:
                continue
            seen.add(cid)
            kind = normalize_type(item.get("claim_type"))
            job_id = str(item.get("annotation_job_id") or parent.get("annotation_job_id") or "")
            if job_id not in jobs:
                raise KeyError(f"annotation job not found in {manifest_path}: {job_id}")
            rows.append({
                "sample_id": "s31isem_" + stable(split, cid)[:20],
                "split": split,
                "sample_kind": "verified_positive_semantic",
                "task_type": "semantic_" + kind,
                "problem": semantic_question(kind),
                "options": [],
                "target_answer": statement,
                "graph_text": "Verified human-centric graph evidence:\n" + graph_context(item),
                "video_key": item.get("video_key") or parent.get("video_key"),
                "video_path": jobs[job_id]["video_path"],
                "source_claim_id": cid,
                "source_dataset": item.get("dataset") or parent.get("dataset"),
                "benchmark_ground_truth_used": False,
            })
    return rows


def deterministic_rows(path, split):
    rows = []
    for old in load_jsonl(path):
        if old.get("sample_kind") != "deterministic_graph_qa":
            continue
        choices = [str(x) for x in old.get("choices", [])]
        answer = str((old.get("target") or {}).get("answer", "")).strip()
        matches = [x for x in choices if x.strip() == answer]
        if len(matches) != 1:
            raise ValueError(f"deterministic answer mismatch: {old.get('qa_id')}")
        rows.append({
            "sample_id": str(old["qa_id"]),
            "split": split,
            "sample_kind": "deterministic_graph_qa",
            "task_type": str(old.get("task_type") or "deterministic_graph_qa"),
            "problem": str(old["question"]),
            "options": choices,
            "target_answer": answer,
            "graph_text": str(old["graph_context"]),
            "video_key": old["video_key"],
            "video_path": old["video_path"],
            "source_claim_id": None,
            "source_dataset": old.get("source_dataset"),
            "benchmark_ground_truth_used": False,
        })
    return rows


def validate(rows, split):
    required = ("sample_id", "split", "sample_kind", "task_type", "problem", "target_answer", "graph_text", "video_key", "video_path")
    for row in rows:
        missing = [k for k in required if not row.get(k)]
        if missing:
            raise ValueError(f"{row.get('sample_id')} missing {missing}")
        if row["split"] != split or row.get("benchmark_ground_truth_used") is not False:
            raise ValueError(f"protocol violation: {row['sample_id']}")
    ids = [x["sample_id"] for x in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate {split} sample_id")


def main(args):
    train = deterministic_rows(args.old_s24 / "s24_train.jsonl", "train") + semantic_rows(args.train_verified, "train", args.train_manifest)
    dev = deterministic_rows(args.old_s24 / "s24_development.jsonl", "development") + semantic_rows(args.dev_verified, "development", args.dev_manifest)
    train.sort(key=lambda x: stable("ORDER", x["sample_id"]))
    dev.sort(key=lambda x: stable("ORDER", x["sample_id"]))
    validate(train, "train")
    validate(dev, "development")
    train_videos = {x["video_key"] for x in train}
    dev_videos = {x["video_key"] for x in dev}
    overlap = train_videos & dev_videos
    if overlap:
        raise ValueError(f"train/development video leakage: {len(overlap)}")
    missing = [x["sample_id"] for x in train + dev if not Path(x["video_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"missing videos: {len(missing)}, first={missing[:5]}")

    train_path = args.output / "s31i_train.jsonl"
    dev_path = args.output / "s31i_development.jsonl"
    atomic_jsonl(train_path, train)
    atomic_jsonl(dev_path, dev)
    summary = {
        "schema_version": "s31i_positive_graph_sft_dataset_v1",
        "status": "PASS",
        "train_rows": len(train), "development_rows": len(dev),
        "train_kinds": dict(Counter(x["sample_kind"] for x in train)),
        "development_kinds": dict(Counter(x["sample_kind"] for x in dev)),
        "train_task_types": dict(Counter(x["task_type"] for x in train)),
        "development_task_types": dict(Counter(x["task_type"] for x in dev)),
        "train_video_count": len(train_videos), "development_video_count": len(dev_videos),
        "train_development_video_overlap": 0,
        "negative_examples_constructed": False,
        "benchmark_ground_truth_used": False,
        "products": {
            "train": {"path": str(train_path), "sha256": sha(train_path)},
            "development": {"path": str(dev_path), "sha256": sha(dev_path)},
        },
    }
    atomic_json(args.output / "s31i_protocol_and_freeze.json", summary)
    print("S31I POSITIVE GRAPH-SFT DATASET FREEZE")
    print("=" * 100)
    print("Train / development:", len(train), "/", len(dev))
    print("Train kinds:", summary["train_kinds"])
    print("Development kinds:", summary["development_kinds"])
    print("Train/development video overlap: 0")
    print("Negative examples constructed: NO")
    print("Benchmark GT read: NO")
    print("FINAL_AUDIT: PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_verified", type=Path, default=TRAIN)
    p.add_argument("--dev_verified", type=Path, default=DEV)
    p.add_argument("--old_s24", type=Path, default=OLD_S24)
    p.add_argument("--train_manifest", type=Path, default=TRAIN_MANIFEST)
    p.add_argument("--dev_manifest", type=Path, default=DEV_MANIFEST)
    p.add_argument("--output", type=Path, default=OUT)
    main(p.parse_args())
