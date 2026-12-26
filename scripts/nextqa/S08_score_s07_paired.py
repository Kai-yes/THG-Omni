#!/usr/bin/env python3
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from S02_score_nextqa import (
    ROOT, ANSWER_PATH, TYPE_ORDER, GROUPS,
    load_rows, sample_id, normalize_gold,
    normalize_prediction, accuracy,
    bootstrap_difference, sha256,
)

BASE = ROOT / "outputs/nextqa/s07_paired_graph_inference_v3"
NO_PATH = BASE / "thg_no_graph/nextqa_thg_no_graph_test_8564.json"
GRAPH_PATH = BASE / "thg_matched_graph/nextqa_thg_matched_graph_test_8564.json"
OUTPUT = BASE / "s07_v3_paired_scoring.json"


def to_map(rows, name):
    result = {}
    for row in rows:
        sid = sample_id(row)
        if sid in result:
            raise RuntimeError(f"Duplicate {name} ID: {sid}")
        result[sid] = row
    return result


def score_subset(no_ok, graph_ok, mask, seed):
    a = no_ok[mask]
    b = graph_ok[mask]

    result = {
        "count": int(len(a)),
        "no_graph_accuracy_percent": accuracy(a),
        "matched_graph_accuracy_percent": accuracy(b),
        "no_graph_correct": int(a.sum()),
        "matched_graph_correct": int(b.sum()),
        "wrong_to_correct": int((~a & b).sum()),
        "correct_to_wrong": int((a & ~b).sum()),
    }
    result.update(bootstrap_difference(a, b, seed=seed))
    return result


def main():
    answers = load_rows(ANSWER_PATH)
    no_rows = load_rows(NO_PATH)
    graph_rows = load_rows(GRAPH_PATH)

    assert len(answers) == len(no_rows) == len(graph_rows) == 8564

    gold_map = to_map(answers, "gold")
    no_map = to_map(no_rows, "no graph")
    graph_map = to_map(graph_rows, "matched graph")

    assert set(gold_map) == set(no_map) == set(graph_map)

    ids = [sample_id(row) for row in answers]

    gold = np.array([normalize_gold(gold_map[i]) for i in ids])
    no_pred = np.array([
        normalize_prediction(no_map[i].get("prediction")) for i in ids
    ])
    graph_pred = np.array([
        normalize_prediction(graph_map[i].get("prediction")) for i in ids
    ])

    assert all(p is not None for p in no_pred)
    assert all(p is not None for p in graph_pred)

    for name, rows in [("no_graph", no_map), ("matched_graph", graph_map)]:
        assert all(
            str(rows[i].get("raw_output") or "").strip() in "ABCDE"
            and len(str(rows[i].get("raw_output") or "").strip()) == 1
            for i in ids
        ), f"Non-single-letter output in {name}"

    types = []
    for i in ids:
        a = str(no_map[i].get("question_type") or "")
        b = str(graph_map[i].get("question_type") or "")
        if a != b or a not in TYPE_ORDER:
            raise RuntimeError(f"Question type mismatch: {i}, {a}, {b}")
        types.append(a)

    types = np.array(types)
    no_ok = no_pred == gold
    graph_ok = graph_pred == gold

    changed = int((no_pred != graph_pred).sum())
    assert changed == 629, f"Prediction changes: {changed}, expected 629"

    metrics = {
        "Overall": score_subset(
            no_ok, graph_ok,
            np.ones(len(ids), dtype=bool), 20261017
        )
    }

    for j, (name, members) in enumerate(GROUPS.items(), 1):
        metrics[name] = score_subset(
            no_ok, graph_ok,
            np.isin(types, list(members)), 20261017 + j
        )

    fine = {}
    for j, name in enumerate(TYPE_ORDER, 1):
        fine[name] = score_subset(
            no_ok, graph_ok, types == name, 20261100 + j
        )

    both_correct = int((no_ok & graph_ok).sum())
    no_only = int((no_ok & ~graph_ok).sum())
    graph_only = int((~no_ok & graph_ok).sum())
    both_wrong = int((~no_ok & ~graph_ok).sum())

    discordant = no_only + graph_only
    p = float(binomtest(
        min(no_only, graph_only),
        n=discordant,
        p=0.5,
        alternative="two-sided",
    ).pvalue) if discordant else 1.0

    result = {
        "schema_version": "nextqa_s07_v3_paired_scoring_v1",
        "answer_sha256": sha256(ANSWER_PATH),
        "no_graph_sha256": sha256(NO_PATH),
        "matched_graph_sha256": sha256(GRAPH_PATH),
        "num_samples": len(ids),
        "changed_predictions": changed,
        "unchanged_predictions": len(ids) - changed,
        "metrics": metrics,
        "fine_grained": fine,
        "paired_outcomes": {
            "both_correct": both_correct,
            "no_graph_only_correct": no_only,
            "matched_graph_only_correct": graph_only,
            "both_wrong": both_wrong,
        },
        "mcnemar_exact_p": p,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nMain results")
    print(f"{'Subset':<16} {'N':>6} {'No Graph':>11} {'Matched Graph':>15} {'Delta':>9}")
    for name in ["Causal", "Temporal", "Descriptive", "Overall"]:
        m = metrics[name]
        print(
            f"{name:<16} {m['count']:>6} "
            f"{m['no_graph_accuracy_percent']:>10.2f}% "
            f"{m['matched_graph_accuracy_percent']:>14.2f}% "
            f"{m['difference_points']:>+8.2f}"
        )

    print("\nFine-grained results")
    for name in TYPE_ORDER:
        m = fine[name]
        print(
            f"{name:<3} N={m['count']:>4} "
            f"no_graph={m['no_graph_accuracy_percent']:.2f}% "
            f"matched={m['matched_graph_accuracy_percent']:.2f}% "
            f"delta={m['difference_points']:+.2f}"
        )

    print("\nChanged predictions:", changed)
    print("Paired outcomes:", result["paired_outcomes"])
    print("McNemar exact p:", p)
    print(
        "Overall bootstrap 95% CI (percentage points):",
        metrics["Overall"]["bootstrap_95_percent_ci_points"]
    )
    print("OUTPUT:", OUTPUT)
    print("FINAL_AUDIT: PASS")


if __name__ == "__main__":
    main()
