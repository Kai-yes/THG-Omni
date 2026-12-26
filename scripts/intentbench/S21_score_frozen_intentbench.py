#!/usr/bin/env python3
"""Final leakage-controlled scoring for the frozen IntentBench predictions."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED_PREDICTION_HASHES = {
    "frozen": "8e35544843ef677d5d3cdb412a0eb6e111457934acf6685423b717d0892b7481",
    "task_lora": "973bdba4c58443b0e65d07fc884763492611dbe89c061342d86dfe1d23889942",
    "graph_lora": "b727e1d234b596bdbd93da545e6a026fe2829ea40a855ff9baa547aa9fcedc4b",
}

EXPECTED_QA_HASH = "aeba0467c01f78ff202c2c9db900526516764b55c9efea192badd63fa0e02bed"
EXPECTED_COUNTS = {"Socialiq": 2356, "EMER": 133, "MDPE": 199}
SOCIAL_TYPES = ["why", "how", "what", "when", "who/which", "other"]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def sample_id(row):
    return row.get("id", row.get("sample_id"))


def normalize_letters(value):
    if isinstance(value, list):
        raw = value
    else:
        raw = re.findall(r"(?<![A-Za-z])([A-F])(?![A-Za-z])", str(value).upper())
    result = sorted({str(x).strip().upper() for x in raw if str(x).strip().upper() in "ABCDEF"})
    if not result:
        raise RuntimeError("Empty or invalid option-set label encountered.")
    return tuple(result)


def normalize_yes_no(value):
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int) and not isinstance(value, bool) and value in {0, 1}:
        return "yes" if value == 1 else "no"
    text = str(value).strip().lower()
    mapping = {"yes": "yes", "no": "no", "true": "yes", "false": "no", "1": "yes", "0": "no"}
    if text not in mapping:
        raise RuntimeError("Invalid MDPE yes/no label encountered.")
    return mapping[text]


def f1_set(pred, gold):
    pred, gold = set(pred), set(gold)
    denom = len(pred) + len(gold)
    return 0.0 if denom == 0 else 2.0 * len(pred & gold) / denom


def precision_set(pred, gold):
    pred, gold = set(pred), set(gold)
    return 0.0 if not pred else len(pred & gold) / len(pred)


def recall_set(pred, gold):
    pred, gold = set(pred), set(gold)
    return 0.0 if not gold else len(pred & gold) / len(gold)


def exact_mcnemar_p(rescue, harm):
    n = rescue + harm
    if n == 0:
        return 1.0
    k = min(rescue, harm)
    lower = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * lower)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return 0.0
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def bootstrap_delta(first, second, iterations=10000, seed=20260904):
    if len(first) != len(second) or not first:
        raise RuntimeError("Invalid paired bootstrap inputs.")
    rng = random.Random(seed)
    deltas = []
    n = len(first)
    paired_delta = [b - a for a, b in zip(first, second)]
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            total += paired_delta[rng.randrange(n)]
        deltas.append(100.0 * total / n)
    return [percentile(deltas, 0.025), percentile(deltas, 0.975)]


def resolve_manifest_rows(manifest):
    if isinstance(manifest, list):
        return manifest
    for key in ("samples", "rows", "data", "inference_safe", "manifest"):
        value = manifest.get(key)
        if isinstance(value, list):
            return value
    raise RuntimeError("Could not locate sample rows in the S18 manifest.")


def main(args):
    pred_dir = Path(args.prediction_dir)
    prediction_paths = {name: pred_dir / f"{name}_2688.json" for name in EXPECTED_PREDICTION_HASHES}

    # Hashes are verified before any GT file is opened.
    for name, path in prediction_paths.items():
        if not path.exists():
            raise RuntimeError(f"Missing prediction file: {path}")
        actual = sha256(path)
        expected = EXPECTED_PREDICTION_HASHES[name]
        if actual != expected:
            raise RuntimeError(f"Prediction hash mismatch for {name}: {actual}")

    predictions = {name: load_json(path) for name, path in prediction_paths.items()}
    reference_ids = [sample_id(row) for row in predictions["frozen"]]
    if len(reference_ids) != 2688 or len(set(reference_ids)) != 2688:
        raise RuntimeError("Frozen prediction IDs are not 2,688 unique values.")
    for name, rows in predictions.items():
        ids = [sample_id(row) for row in rows]
        if ids != reference_ids:
            raise RuntimeError(f"Prediction ID order mismatch: {name}")

    # First and only point at which GT is opened.
    qa_path = Path(args.qa)
    manifest_path = Path(args.manifest)
    if sha256(qa_path) != EXPECTED_QA_HASH:
        raise RuntimeError(f"qa.json hash mismatch: {sha256(qa_path)}")
    qa_rows = load_json(qa_path)
    manifest_rows = resolve_manifest_rows(load_json(manifest_path))
    manifest_by_id = {row.get("sample_id", row.get("id")): row for row in manifest_rows}
    if len(qa_rows) != 2689:
        raise RuntimeError(f"Expected 2,689 QA rows, found {len(qa_rows)}")

    gold = {}
    metadata = {}
    for sid in reference_ids:
        if sid not in manifest_by_id:
            raise RuntimeError(f"Prediction ID absent from S18 manifest: {sid}")
        item = manifest_by_id[sid]
        index = item.get("original_row_index")
        if not isinstance(index, int) or not (0 <= index < len(qa_rows)):
            raise RuntimeError(f"Invalid original_row_index for {sid}")
        source_row = qa_rows[index]
        dataset = item.get("source", item.get("dataset", source_row.get("source")))
        if dataset != source_row.get("source"):
            raise RuntimeError(f"Dataset mismatch for {sid}")
        if dataset in {"Socialiq", "EMER"}:
            gold[sid] = normalize_letters(source_row.get("answer"))
        elif dataset == "MDPE":
            gold[sid] = normalize_yes_no(source_row.get("answer"))
        else:
            raise RuntimeError(f"Unexpected dataset for {sid}: {dataset}")
        metadata[sid] = {
            "dataset": dataset,
            "social_type": str(source_row.get("Type", "other")).strip().lower(),
        }

    counts = Counter(metadata[sid]["dataset"] for sid in reference_ids)
    if dict(counts) != EXPECTED_COUNTS:
        raise RuntimeError(f"Unexpected scored dataset counts: {dict(counts)}")

    condition_metrics = {}
    per_sample_scores = {}
    per_sample_exact = {}

    for condition, rows in predictions.items():
        row_by_id = {sample_id(row): row for row in rows}
        scores, exacts = {}, {}
        social_correct = defaultdict(list)
        emer_f1, emer_p, emer_r, emer_exact = [], [], [], []
        mdpe_correct = []

        for sid in reference_ids:
            row = row_by_id[sid]
            dataset = metadata[sid]["dataset"]
            target = gold[sid]
            if dataset == "Socialiq":
                pred = normalize_letters(row.get("prediction_set"))
                correct = float(pred == target)
                social_type = metadata[sid]["social_type"]
                if social_type not in SOCIAL_TYPES:
                    social_type = "other"
                social_correct[social_type].append(correct)
                scores[sid] = correct
                exacts[sid] = correct
            elif dataset == "EMER":
                pred = normalize_letters(row.get("prediction_set"))
                score = f1_set(pred, target)
                exact = float(pred == target)
                emer_f1.append(score)
                emer_p.append(precision_set(pred, target))
                emer_r.append(recall_set(pred, target))
                emer_exact.append(exact)
                scores[sid] = score
                exacts[sid] = exact
            else:
                pred = normalize_yes_no(row.get("prediction"))
                correct = float(pred == target)
                mdpe_correct.append(correct)
                scores[sid] = correct
                exacts[sid] = correct

        social_by_type = {
            key: 100.0 * sum(social_correct[key]) / len(social_correct[key])
            for key in SOCIAL_TYPES
        }
        social_all = [scores[sid] for sid in reference_ids if metadata[sid]["dataset"] == "Socialiq"]
        benchmark_scores = [scores[sid] for sid in reference_ids]
        eight_column_values = [social_by_type[key] for key in SOCIAL_TYPES]
        eight_column_values += [100.0 * sum(emer_f1) / len(emer_f1), 100.0 * sum(mdpe_correct) / len(mdpe_correct)]

        condition_metrics[condition] = {
            "social_iq": {
                "n": len(social_all),
                "accuracy_percent": 100.0 * sum(social_all) / len(social_all),
                "accuracy_by_question_type_percent": social_by_type,
                "counts_by_question_type": {key: len(social_correct[key]) for key in SOCIAL_TYPES},
            },
            "emer": {
                "n": len(emer_f1),
                "sample_f1_percent": 100.0 * sum(emer_f1) / len(emer_f1),
                "sample_precision_percent": 100.0 * sum(emer_p) / len(emer_p),
                "sample_recall_percent": 100.0 * sum(emer_r) / len(emer_r),
                "exact_match_percent": 100.0 * sum(emer_exact) / len(emer_exact),
            },
            "mdpe": {
                "n": len(mdpe_correct),
                "accuracy_percent": 100.0 * sum(mdpe_correct) / len(mdpe_correct),
            },
            "intentbench": {
                "n": len(benchmark_scores),
                "sample_weighted_score_percent": 100.0 * sum(benchmark_scores) / len(benchmark_scores),
                "eight_column_macro_average_percent": sum(eight_column_values) / len(eight_column_values),
            },
        }
        per_sample_scores[condition] = scores
        per_sample_exact[condition] = exacts

    pairs = [
        ("frozen", "task_lora", "frozen_to_task_lora"),
        ("task_lora", "graph_lora", "task_lora_to_graph_lora"),
        ("frozen", "graph_lora", "frozen_to_graph_lora"),
    ]
    comparisons = {}
    for first, second, label in pairs:
        comparisons[label] = {}
        for dataset in ("Socialiq", "EMER", "MDPE", "ALL"):
            ids = [
                sid for sid in reference_ids
                if dataset == "ALL" or metadata[sid]["dataset"] == dataset
            ]
            a = [per_sample_scores[first][sid] for sid in ids]
            b = [per_sample_scores[second][sid] for sid in ids]
            ea = [per_sample_exact[first][sid] for sid in ids]
            eb = [per_sample_exact[second][sid] for sid in ids]
            rescue = sum(x == 0.0 and y == 1.0 for x, y in zip(ea, eb))
            harm = sum(x == 1.0 and y == 0.0 for x, y in zip(ea, eb))
            comparisons[label][dataset] = {
                "n": len(ids),
                "mean_score_first_percent": 100.0 * sum(a) / len(a),
                "mean_score_second_percent": 100.0 * sum(b) / len(b),
                "delta_second_minus_first_pp": 100.0 * (sum(b) - sum(a)) / len(a),
                "bootstrap_95_ci_pp": bootstrap_delta(a, b, args.bootstrap, args.seed),
                "exact_match_rescue": rescue,
                "exact_match_harm": harm,
                "mcnemar_exact_p": exact_mcnemar_p(rescue, harm),
            }

    result = {
        "protocol": "IntentBench S21 frozen final scoring v1",
        "prediction_hashes_verified": True,
        "qa_hash_verified": True,
        "scored_sample_count": 2688,
        "excluded_sample_id": "IntentBench_002675",
        "metrics": condition_metrics,
        "paired_comparisons": comparisons,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 108)
    print("INTENTBENCH S21 - FROZEN FINAL SCORING")
    print("=" * 108)
    print("Prediction hashes verified: YES")
    print("QA hash verified: YES")
    print("Scored samples: 2688")
    print("Dataset counts:", dict(counts))
    for condition in ("frozen", "task_lora", "graph_lora"):
        m = condition_metrics[condition]
        print("-" * 108)
        print("Condition:", condition)
        print("Social-IQ accuracy: %.4f%%" % m["social_iq"]["accuracy_percent"])
        print("Social-IQ types:", {k: round(v, 4) for k, v in m["social_iq"]["accuracy_by_question_type_percent"].items()})
        print("EMER sample F1: %.4f%%" % m["emer"]["sample_f1_percent"])
        print("EMER exact match: %.4f%%" % m["emer"]["exact_match_percent"])
        print("MDPE accuracy: %.4f%%" % m["mdpe"]["accuracy_percent"])
        print("IntentBench sample-weighted score: %.4f%%" % m["intentbench"]["sample_weighted_score_percent"])
        print("IntentBench 8-column macro average: %.4f%%" % m["intentbench"]["eight_column_macro_average_percent"])
    for label, blocks in comparisons.items():
        print("-" * 108)
        print("Comparison:", label)
        for dataset in ("Socialiq", "EMER", "MDPE", "ALL"):
            x = blocks[dataset]
            print(
                dataset,
                "delta=%.4f pp" % x["delta_second_minus_first_pp"],
                "CI=[%.4f, %.4f]" % tuple(x["bootstrap_95_ci_pp"]),
                "rescue/harm=%d/%d" % (x["exact_match_rescue"], x["exact_match_harm"]),
                "McNemar p=%.8f" % x["mcnemar_exact_p"],
            )
    print("-" * 108)
    print("Output:", output_path.resolve())
    print("[PASS] Frozen predictions scored against GT.")
    print("=" * 108)


def parse_args():
    root = _thg.ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction_dir", default=str(root / "outputs/intentbench/s20_matched_inference/formal_v1"))
    parser.add_argument("--manifest", default=str(root / "outputs/intentbench/s18_frozen_manifest/intentbench_s18_inference_safe_2689.json"))
    parser.add_argument("--qa", default=str(_thg.INTENT / 'videos/qa.json'))
    parser.add_argument("--output", default=str(root / "outputs/intentbench/s21_scoring/intentbench_s21_frozen_metrics.json"))
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260904)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
