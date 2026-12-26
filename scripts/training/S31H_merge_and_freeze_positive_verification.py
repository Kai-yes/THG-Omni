#!/usr/bin/env python3
"""Merge S31G verification passes and freeze one verdict per candidate claim."""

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
BASE = ROOT / "outputs/training/s31g_humanomniv2_positive_verification_v1/train_601_fps10_c2_t3072/s31g_humanomniv2_judgments.json"
FALLBACK = ROOT / "outputs/training/s31g_humanomniv2_positive_verification_v1/train_601_single_fallback/s31g_humanomniv2_judgments.json"
EXACT = ROOT / "outputs/training/s31g_humanomniv2_positive_verification_v1/train_601_exact_retry/s31g_humanomniv2_judgments.json"
OUT = ROOT / "outputs/training/s31h_train_positive_verification_freeze_v1"
VALID_VERDICTS = {"supported", "unsupported", "uncertain"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def normalized_claim_type(value):
    value = str(value or "").strip()
    return {"intent_hypothese": "intent_hypothesis", "intent_hypotheses": "intent_hypothesis"}.get(value, value)


def collect(path, source, priority):
    rows = load(path)
    accepted = []
    malformed = 0
    for row in rows:
        if not row.get("schema_valid"):
            continue
        for judgment in row.get("judgments", []):
            cid = str(judgment.get("claim_id") or "").strip()
            verdict = str(judgment.get("verdict") or "").strip().lower()
            if not cid or verdict not in VALID_VERDICTS:
                malformed += 1
                continue
            item = dict(judgment)
            item["claim_id"] = cid
            item["claim_type"] = normalized_claim_type(item.get("claim_type"))
            item["verification_source"] = source
            item["source_unit_id"] = row.get("unit_id")
            item["annotation_job_id"] = row.get("annotation_job_id")
            item["dataset"] = row.get("dataset")
            item["video_key"] = row.get("video_key")
            item["audio_used"] = bool(row.get("audio_used"))
            item["priority"] = priority
            accepted.append(item)
    if malformed:
        raise ValueError(f"{path}: {malformed} malformed judgments in schema-valid rows")
    return rows, accepted


def main(args):
    inputs = [(args.base, "main", 0), (args.fallback, "single_fallback", 1)]
    if args.exact.is_file():
        inputs.append((args.exact, "exact_retry", 2))
    elif args.require_exact:
        raise FileNotFoundError(args.exact)

    by_claim = {}
    input_summary = []
    for path, source, priority in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
        rows, judgments = collect(path, source, priority)
        input_summary.append({
            "source": source, "path": str(path), "sha256": sha(path),
            "rows": len(rows), "schema_valid_rows": sum(bool(x.get("schema_valid")) for x in rows),
            "valid_judgments": len(judgments),
        })
        for item in judgments:
            old = by_claim.get(item["claim_id"])
            if old is None or item["priority"] > old["priority"]:
                by_claim[item["claim_id"]] = item
            elif item["priority"] == old["priority"] and item["verdict"] != old["verdict"]:
                raise ValueError(f"conflicting duplicate claim at equal priority: {item['claim_id']}")

    frozen = []
    for cid in sorted(by_claim):
        item = dict(by_claim[cid])
        item.pop("priority", None)
        item["benchmark_ground_truth_used"] = False
        item["humanomniv2_is_human_ground_truth"] = False
        frozen.append(item)

    if args.expected_claims is not None and len(frozen) != args.expected_claims:
        raise ValueError(
            f"coverage incomplete: expected {args.expected_claims} unique claims, got {len(frozen)}. "
            "Run exact retry for remaining invalid units before freezing."
        )

    ids = [x["claim_id"] for x in frozen]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate claim_id after merge")
    verdicts = Counter(x["verdict"] for x in frozen)
    types = Counter(x["claim_type"] for x in frozen)
    jobs = {x["annotation_job_id"] for x in frozen}
    videos = {x["video_key"] for x in frozen}
    if any(x["benchmark_ground_truth_used"] for x in frozen):
        raise ValueError("benchmark ground truth flag is not false")

    output = args.output / "s31h_train_verified_claims.json"
    atomic_json(output, frozen)
    summary = {
        "schema_version": "s31h_positive_verification_freeze_v1",
        "status": "PASS",
        "inputs": input_summary,
        "unique_claims": len(frozen),
        "unique_annotation_jobs": len(jobs),
        "unique_video_keys": len(videos),
        "verdicts": dict(verdicts),
        "claim_types": dict(types),
        "supported_claims": verdicts.get("supported", 0),
        "benchmark_ground_truth_used": False,
        "humanomniv2_is_human_ground_truth": False,
    }
    atomic_json(args.output / "s31h_summary.json", summary)
    summary["output_sha256"] = sha(output)
    atomic_json(args.output / "s31h_summary.json", summary)

    print("S31H TRAIN POSITIVE VERIFICATION FREEZE")
    print("=" * 100)
    print("Unique claims:", len(frozen))
    print("Unique jobs / videos:", len(jobs), "/", len(videos))
    print("Verdicts:", dict(verdicts))
    print("Claim types:", dict(types))
    print("Output:", output)
    print("Output SHA256:", summary["output_sha256"])
    print("Semantic contents printed: NO")
    print("Benchmark GT read: NO")
    print("FINAL_AUDIT: PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--fallback", type=Path, default=FALLBACK)
    p.add_argument("--exact", type=Path, default=EXACT)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--expected_claims", type=int, default=6186)
    p.add_argument("--require_exact", action="store_true")
    main(p.parse_args())
