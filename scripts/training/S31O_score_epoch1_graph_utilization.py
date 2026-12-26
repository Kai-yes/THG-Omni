#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Score the paired S31N graph/no-graph frozen predictions."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = _thg.ROOT

S26_PATH = (
    ROOT
    / "outputs/training/"
      "s26_frozen_finegrained_graph_qa_v1/"
      "s26_final_test.jsonl"
)

GRAPH_PATH = (
    ROOT
    / "outputs/training/"
      "s31n_epoch1_graph_utilization_v1/"
      "formal_v1/epoch1_graph_172.json"
)

NO_GRAPH_PATH = (
    ROOT
    / "outputs/training/"
      "s31n_epoch1_graph_utilization_v1/"
      "formal_v1/epoch1_no_graph_172.json"
)

OUTPUT = (
    ROOT
    / "outputs/training/"
      "s31o_epoch1_graph_utilization_scoring_v1/"
      "s31o_metrics.json"
)

EXPECTED_S26_SHA256 = (
    "7584a2a4216ab0143ad954f299d5b9ae"
    "c3a818fc89e222e6814117bead073d69"
)

EXPECTED_GRAPH_SHA256 = (
    "7da26ef76d460a6f7c575f03253e1077"
    "d34967a3ed2b48104b2c023acdf073e5"
)

EXPECTED_NO_GRAPH_SHA256 = (
    "b0f94afeec8859d2b8be97b234e871c3"
    "51d860c624868a084d2efd1bdac0d625"
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path, expected):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA256 mismatch for {path}: "
            f"expected={expected}, actual={actual}"
        )
    return actual


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def accuracy(flags):
    return 100.0 * sum(flags) / len(flags)


def exact_mcnemar(rescue, harm):
    discordant = rescue + harm
    if discordant == 0:
        return 1.0

    lower = min(rescue, harm)
    probability = sum(
        math.comb(discordant, k)
        for k in range(lower + 1)
    ) / (2 ** discordant)

    return min(1.0, 2.0 * probability)


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))

    if lower == upper:
        return ordered[lower]

    fraction = position - lower
    return (
        ordered[lower] * (1.0 - fraction)
        + ordered[upper] * fraction
    )


def bootstrap_delta_ci(
    no_graph_correct,
    graph_correct,
    repetitions=20000,
):
    seed_text = (
        EXPECTED_GRAPH_SHA256
        + EXPECTED_NO_GRAPH_SHA256
    )
    seed = int(
        hashlib.sha256(
            seed_text.encode("utf-8")
        ).hexdigest()[:16],
        16,
    )
    generator = random.Random(seed)
    size = len(graph_correct)
    deltas = []

    for _ in range(repetitions):
        total = 0
        for _ in range(size):
            index = generator.randrange(size)
            total += (
                int(graph_correct[index])
                - int(no_graph_correct[index])
            )
        deltas.append(100.0 * total / size)

    return [
        percentile(deltas, 0.025),
        percentile(deltas, 0.975),
    ]


def load_predictions(path, condition, target_ids):
    rows = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    if not isinstance(rows, list) or len(rows) != 172:
        raise RuntimeError(
            f"{condition}: expected 172 prediction rows"
        )

    ids = [str(row.get("id")) for row in rows]
    if ids != target_ids:
        raise RuntimeError(
            f"{condition}: prediction ID order mismatch"
        )

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            f"{condition}: duplicate prediction IDs"
        )

    forbidden = {
        "target",
        "answer",
        "correct_answer",
        "evidence",
        "solution",
        "correctness",
    }

    predictions = {}
    for row in rows:
        if row.get("condition") != condition:
            raise RuntimeError(
                f"{condition}: condition mismatch"
            )

        leaked = forbidden & set(row)
        if leaked:
            raise RuntimeError(
                f"{condition}: forbidden fields {sorted(leaked)}"
            )

        prediction = row.get("prediction")
        if prediction not in {"A", "B", "C"}:
            raise RuntimeError(
                f"{condition}: invalid prediction {prediction}"
            )

        predictions[str(row["id"])] = prediction

    return predictions


def condition_metrics(
    target_rows,
    predictions,
):
    flags = []
    by_type = defaultdict(list)
    counts = Counter()
    confusion = Counter()

    for row in target_rows:
        qa_id = str(row["qa_id"])
        truth = row["target"]["answer"]
        prediction = predictions[qa_id]
        claim_type = str(row["semantic_claim_type"])

        correct = prediction == truth
        flags.append(correct)
        by_type[claim_type].append(correct)
        counts[prediction] += 1
        confusion[f"{truth}->{prediction}"] += 1

    per_type = {
        claim_type: {
            "correct": sum(values),
            "total": len(values),
            "accuracy_percent": accuracy(values),
        }
        for claim_type, values in sorted(by_type.items())
    }

    macro = (
        sum(item["accuracy_percent"] for item in per_type.values())
        / len(per_type)
    )

    return {
        "correct": sum(flags),
        "total": len(flags),
        "accuracy_percent": accuracy(flags),
        "macro_type_accuracy_percent": macro,
        "per_type": per_type,
        "prediction_counts": dict(counts),
        "confusion": dict(confusion),
    }, flags


def main():
    hashes = {
        "s26": require_hash(
            S26_PATH,
            EXPECTED_S26_SHA256,
        ),
        "epoch1_graph": require_hash(
            GRAPH_PATH,
            EXPECTED_GRAPH_SHA256,
        ),
        "epoch1_no_graph": require_hash(
            NO_GRAPH_PATH,
            EXPECTED_NO_GRAPH_SHA256,
        ),
    }

    targets = load_jsonl(S26_PATH)
    if len(targets) != 172:
        raise RuntimeError(
            f"Expected 172 targets, got {len(targets)}"
        )

    target_ids = [
        str(row["qa_id"])
        for row in targets
    ]

    if len(target_ids) != len(set(target_ids)):
        raise RuntimeError("Duplicate target IDs")

    answer_counts = Counter()
    claim_counts = Counter()

    for row in targets:
        truth = row["target"]["answer"]
        if truth not in {"A", "B"}:
            raise RuntimeError(
                f"Invalid frozen target: {truth}"
            )
        answer_counts[truth] += 1
        claim_counts[str(row["semantic_claim_type"])] += 1

    graph_predictions = load_predictions(
        GRAPH_PATH,
        "epoch1_graph",
        target_ids,
    )
    no_graph_predictions = load_predictions(
        NO_GRAPH_PATH,
        "epoch1_no_graph",
        target_ids,
    )

    graph_metrics, graph_correct = condition_metrics(
        targets,
        graph_predictions,
    )
    no_graph_metrics, no_graph_correct = condition_metrics(
        targets,
        no_graph_predictions,
    )

    rescue = sum(
        (not before) and after
        for before, after in zip(
            no_graph_correct,
            graph_correct,
        )
    )
    harm = sum(
        before and (not after)
        for before, after in zip(
            no_graph_correct,
            graph_correct,
        )
    )
    same_predictions = sum(
        no_graph_predictions[qa_id]
        == graph_predictions[qa_id]
        for qa_id in target_ids
    )

    delta = (
        graph_metrics["accuracy_percent"]
        - no_graph_metrics["accuracy_percent"]
    )

    comparison = {
        "direction": "epoch1_no_graph_to_epoch1_graph",
        "delta_percentage_points": delta,
        "bootstrap_95_ci_percentage_points":
            bootstrap_delta_ci(
                no_graph_correct,
                graph_correct,
            ),
        "rescued_by_graph": rescue,
        "harmed_by_graph": harm,
        "mcnemar_exact_pvalue":
            exact_mcnemar(rescue, harm),
        "same_predictions": same_predictions,
        "same_prediction_percent":
            100.0 * same_predictions / 172,
    }

    result = {
        "status": "PASS",
        "rows": 172,
        "selected_epoch": 1,
        "checkpoint_selection":
            "first_completed_epoch_due_to_time_constraint",
        "hashes": hashes,
        "target_answer_counts": dict(answer_counts),
        "claim_type_counts": dict(claim_counts),
        "conditions": {
            "epoch1_no_graph": no_graph_metrics,
            "epoch1_graph": graph_metrics,
        },
        "comparison": comparison,
        "prediction_files_contained_target_fields": False,
        "predictions_modified_after_inference": False,
        "humanomniv2_is_human_ground_truth": False,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    temporary.replace(OUTPUT)

    print("=" * 100)
    print("S31O EPOCH-1 GRAPH UTILIZATION SCORING")
    print("=" * 100)
    print("Prediction hashes verified: YES")
    print("S26 hash verified: YES")
    print("Rows:", len(targets))
    print("Target answers:", dict(answer_counts))
    print("Claim types:", dict(claim_counts))

    for name in (
        "epoch1_no_graph",
        "epoch1_graph",
    ):
        metric = result["conditions"][name]
        print("-" * 100)
        print("Condition:", name)
        print(
            "Accuracy:",
            f"{metric['correct']}/{metric['total']}",
            f"= {metric['accuracy_percent']:.4f}%",
        )
        print(
            "Macro type accuracy:",
            f"{metric['macro_type_accuracy_percent']:.4f}%",
        )
        print(
            "Per type:",
            {
                key: round(
                    value["accuracy_percent"],
                    4,
                )
                for key, value
                in metric["per_type"].items()
            },
        )
        print(
            "Prediction counts:",
            metric["prediction_counts"],
        )

    print("-" * 100)
    print(
        "Delta (graph - no graph):",
        f"{delta:.4f} pp",
    )
    print(
        "Bootstrap 95% CI:",
        [
            round(value, 4)
            for value in comparison[
                "bootstrap_95_ci_percentage_points"
            ]
        ],
    )
    print(
        "Rescue / harm:",
        f"{rescue} / {harm}",
    )
    print(
        "McNemar exact p:",
        f"{comparison['mcnemar_exact_pvalue']:.10f}",
    )
    print(
        "Same predictions:",
        f"{same_predictions}/172",
        f"= {comparison['same_prediction_percent']:.4f}%",
    )
    print("Output:", OUTPUT)
    print("Semantic contents printed: NO")
    print("FINAL_AUDIT: PASS")
    print("=" * 100)


if __name__ == "__main__":
    main()
