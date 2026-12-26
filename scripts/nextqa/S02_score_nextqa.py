#!/usr/bin/env python3
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


ROOT = _thg.ROOT

ANSWER_PATH = (
    ROOT / "outputs/nextqa/s00_frozen_manifest/"
    "nextqa_test_8564_answers.json"
)
BACKBONE_PATH = (
    ROOT / "outputs/nextqa/s01_inference/backbone/"
    "nextqa_backbone_test_8564.json"
)
THG_PATH = (
    ROOT / "outputs/nextqa/s01_inference/thg_no_graph/"
    "nextqa_thg_no_graph_test_8564.json"
)
OUTPUT_PATH = (
    ROOT / "outputs/nextqa/s02_scoring/"
    "nextqa_backbone_vs_thg_no_graph.json"
)

TYPE_ORDER = ["CH", "CW", "TC", "TN", "TP", "DC", "DL", "DO"]
GROUPS = {
    "Causal": {"CH", "CW"},
    "Temporal": {"TC", "TN", "TP"},
    "Descriptive": {"DC", "DL", "DO"},
}


def load_rows(path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    for key in ("samples", "rows", "items", "answers"):
        if isinstance(data.get(key), list):
            return data[key]
    raise RuntimeError(f"Cannot locate rows in {path}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sample_id(row):
    for key in ("sample_id", "id", "qid"):
        if row.get(key) not in (None, ""):
            return str(row[key])
    raise RuntimeError("Missing sample ID")


def normalize_gold(row):
    value = None
    for key in (
        "answer_index",
        "correct_answer_index",
        "answer",
        "label",
        "gold",
    ):
        if row.get(key) not in (None, ""):
            value = row[key]
            break

    if value is None:
        raise RuntimeError(f"Missing gold answer for {sample_id(row)}")

    if isinstance(value, int):
        if 0 <= value <= 4:
            return "ABCDE"[value]

    text = str(value).strip().upper()

    if text in "ABCDE" and len(text) == 1:
        return text

    if text.isdigit() and 0 <= int(text) <= 4:
        return "ABCDE"[int(text)]

    raise RuntimeError(
        f"Invalid gold answer for {sample_id(row)}: {value!r}"
    )


def normalize_prediction(value):
    text = str(value or "").strip().upper()
    return text if len(text) == 1 and text in "ABCDE" else None


def accuracy(correct, mask=None):
    if mask is None:
        selected = correct
    else:
        selected = correct[mask]
    if len(selected) == 0:
        raise RuntimeError("Empty scoring subset")
    return float(selected.mean() * 100.0)


def bootstrap_difference(a, b, seed, repetitions=10000):
    if len(a) != len(b) or len(a) == 0:
        raise RuntimeError("Invalid bootstrap arrays")

    rng = np.random.default_rng(seed)
    delta = b.astype(np.float64) - a.astype(np.float64)
    estimates = np.empty(repetitions, dtype=np.float64)

    for i in range(repetitions):
        indices = rng.integers(0, len(delta), size=len(delta))
        estimates[i] = delta[indices].mean() * 100.0

    low, high = np.percentile(estimates, [2.5, 97.5])
    return {
        "difference_points": float(delta.mean() * 100.0),
        "bootstrap_95_percent_ci_points": [
            float(low),
            float(high),
        ],
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": seed,
    }


def main():
    answers = load_rows(ANSWER_PATH)
    backbone = load_rows(BACKBONE_PATH)
    thg = load_rows(THG_PATH)

    if len(answers) != 8564:
        raise RuntimeError(f"Expected 8564 answers, got {len(answers)}")
    if len(backbone) != 8564 or len(thg) != 8564:
        raise RuntimeError("Prediction files must each contain 8564 rows")

    answer_map = {}
    for row in answers:
        sid = sample_id(row)
        if sid in answer_map:
            raise RuntimeError(f"Duplicate answer ID: {sid}")
        answer_map[sid] = normalize_gold(row)

    backbone_map = {}
    for row in backbone:
        sid = sample_id(row)
        if sid in backbone_map:
            raise RuntimeError(f"Duplicate backbone ID: {sid}")
        backbone_map[sid] = row

    thg_map = {}
    for row in thg:
        sid = sample_id(row)
        if sid in thg_map:
            raise RuntimeError(f"Duplicate THG ID: {sid}")
        thg_map[sid] = row

    if set(answer_map) != set(backbone_map):
        raise RuntimeError("Backbone IDs do not match answer IDs")
    if set(answer_map) != set(thg_map):
        raise RuntimeError("THG IDs do not match answer IDs")

    ordered_ids = [sample_id(row) for row in answers]
    gold = np.array([answer_map[sid] for sid in ordered_ids])

    backbone_pred = np.array([
        normalize_prediction(backbone_map[sid].get("prediction"))
        for sid in ordered_ids
    ])
    thg_pred = np.array([
        normalize_prediction(thg_map[sid].get("prediction"))
        for sid in ordered_ids
    ])

    question_types = np.array([
        str(
            backbone_map[sid].get("question_type")
            or thg_map[sid].get("question_type")
        )
        for sid in ordered_ids
    ])

    if set(question_types) != set(TYPE_ORDER):
        raise RuntimeError(
            f"Unexpected question types: {Counter(question_types)}"
        )

    backbone_correct = backbone_pred == gold
    thg_correct = thg_pred == gold

    metrics = {
        "Overall": {
            "count": len(gold),
            "backbone_accuracy_percent": accuracy(backbone_correct),
            "thg_no_graph_accuracy_percent": accuracy(thg_correct),
        }
    }

    metrics["Overall"].update(
        bootstrap_difference(
            backbone_correct,
            thg_correct,
            seed=20261017,
        )
    )

    for group_index, (group, members) in enumerate(GROUPS.items(), 1):
        mask = np.isin(question_types, list(members))
        entry = {
            "count": int(mask.sum()),
            "backbone_accuracy_percent": accuracy(
                backbone_correct, mask
            ),
            "thg_no_graph_accuracy_percent": accuracy(
                thg_correct, mask
            ),
        }
        entry.update(
            bootstrap_difference(
                backbone_correct[mask],
                thg_correct[mask],
                seed=20261017 + group_index,
            )
        )
        metrics[group] = entry

    type_metrics = {}
    for type_index, question_type in enumerate(TYPE_ORDER, 1):
        mask = question_types == question_type
        entry = {
            "count": int(mask.sum()),
            "backbone_accuracy_percent": accuracy(
                backbone_correct, mask
            ),
            "thg_no_graph_accuracy_percent": accuracy(
                thg_correct, mask
            ),
        }
        entry.update(
            bootstrap_difference(
                backbone_correct[mask],
                thg_correct[mask],
                seed=20261100 + type_index,
            )
        )
        type_metrics[question_type] = entry

    backbone_only = int(
        np.sum(backbone_correct & ~thg_correct)
    )
    thg_only = int(
        np.sum(~backbone_correct & thg_correct)
    )
    both_correct = int(
        np.sum(backbone_correct & thg_correct)
    )
    both_wrong = int(
        np.sum(~backbone_correct & ~thg_correct)
    )

    discordant = backbone_only + thg_only
    mcnemar_p = (
        float(
            binomtest(
                thg_only,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant else 1.0
    )

    result = {
        "schema": "nextqa.s02_scoring.v1",
        "status": "PASS",
        "dataset": "NExT-QA",
        "split": "test",
        "sample_count": 8564,
        "answer_sha256": sha256(ANSWER_PATH),
        "backbone_prediction_sha256": sha256(BACKBONE_PATH),
        "thg_no_graph_prediction_sha256": sha256(THG_PATH),
        "invalid_predictions": {
            "backbone": int(np.sum(backbone_pred == None)),
            "thg_no_graph": int(np.sum(thg_pred == None)),
        },
        "metrics": metrics,
        "type_metrics": type_metrics,
        "paired_outcomes": {
            "both_correct": both_correct,
            "backbone_only_correct": backbone_only,
            "thg_only_correct": thg_only,
            "both_wrong": both_wrong,
        },
        "mcnemar_exact_two_sided_p": mcnemar_p,
        "protocol": {
            "answers_read_only_during_scoring": True,
            "invalid_predictions_counted_as_wrong": True,
            "accuracy_scale": "percent",
            "group_definitions": {
                key: sorted(value)
                for key, value in GROUPS.items()
            },
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nMain results")
    print(
        f"{'Subset':<14}{'N':>7}"
        f"{'Backbone':>13}{'THG-no-graph':>15}{'Delta':>11}"
    )
    for name in ("Causal", "Temporal", "Descriptive", "Overall"):
        row = metrics[name]
        print(
            f"{name:<14}{row['count']:>7d}"
            f"{row['backbone_accuracy_percent']:>12.2f}%"
            f"{row['thg_no_graph_accuracy_percent']:>14.2f}%"
            f"{row['difference_points']:>+10.2f}"
        )

    print("\nFine-grained results")
    for name in TYPE_ORDER:
        row = type_metrics[name]
        print(
            f"{name:<4} N={row['count']:>4d}  "
            f"backbone={row['backbone_accuracy_percent']:.2f}%  "
            f"THG={row['thg_no_graph_accuracy_percent']:.2f}%  "
            f"delta={row['difference_points']:+.2f}"
        )

    print("\nPaired outcomes:", result["paired_outcomes"])
    print("McNemar exact p:", mcnemar_p)
    print("OUTPUT:", OUTPUT_PATH)
    print("FINAL_AUDIT: PASS")


if __name__ == "__main__":
    main()
