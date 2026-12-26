#!/usr/bin/env python3

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path


ROOT = _thg.ROOT

GT_PATH = (
    ROOT
    / "outputs/sample_lists/MER24_samples.json"
)

PREDICTION_FILES = {
    "A_baseline": (
        ROOT
        / "outputs/mer24/s07_qwen25omni/formal_v1/"
        "baseline_150.json"
    ),
    "B_generic": (
        ROOT
        / "outputs/mer24/s07_qwen25omni/formal_v1/"
        "generic_structured_150.json"
    ),
    "C_emotion": (
        ROOT
        / "outputs/mer24/s07_qwen25omni/formal_v1/"
        "emotion_structured_150.json"
    ),
}

EXPECTED_SHA256 = {
    "A_baseline":
        "ffa54e4752f2a1442b787f38f77ca965"
        "fe1166e760f23f5ab6b46a04e010dd0b",

    "B_generic":
        "ecfdeaeb6b963571dc17eba0d724aa2b"
        "47290e8b877ca31eb6601fbea055a9ff",

    "C_emotion":
        "ba345b0b59e31c0353ead897249abe093"
        "2615945ba6c970aa58f5386fc0e3843",
}

OUTPUT_PATH = (
    ROOT
    / "outputs/mer24/s08_scoring/"
    "mer24_s08_frozen_abc_metrics.json"
)

VALID_OPTIONS = set("ABCDEF")
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 42


def file_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def normalize_option_set(value):
    if value is None:
        return None

    if isinstance(value, str):
        letters = [
            part.strip().upper()
            for part in value.split(",")
            if part.strip()
        ]

    elif isinstance(value, list):
        letters = [
            str(part).strip().upper()
            for part in value
            if str(part).strip()
        ]

    else:
        return None

    if not letters:
        return None

    if any(
        len(letter) != 1
        or letter not in VALID_OPTIONS
        for letter in letters
    ):
        return None

    if len(set(letters)) != len(letters):
        return None

    return tuple(
        sorted(
            set(letters),
            key="ABCDEF".index,
        )
    )


def safe_div(numerator, denominator):
    if denominator == 0:
        return 0.0

    return numerator / denominator


def percentile(sorted_values, probability):
    if not sorted_values:
        return None

    position = probability * (
        len(sorted_values) - 1
    )

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return sorted_values[lower]

    weight = position - lower

    return (
        sorted_values[lower] * (1.0 - weight)
        + sorted_values[upper] * weight
    )


def exact_mcnemar_p(rescue, harm):
    discordant = rescue + harm

    if discordant == 0:
        return 1.0

    smaller = min(rescue, harm)

    lower_tail = sum(
        math.comb(discordant, k)
        for k in range(smaller + 1)
    ) / (2 ** discordant)

    return min(
        1.0,
        2.0 * lower_tail,
    )


def bootstrap_accuracy_delta(
    first_correct,
    second_correct,
):
    rng = random.Random(
        BOOTSTRAP_SEED
    )

    n = len(first_correct)
    deltas = []

    for _ in range(BOOTSTRAP_SAMPLES):
        delta_sum = 0

        for _ in range(n):
            index = rng.randrange(n)

            delta_sum += (
                int(second_correct[index])
                - int(first_correct[index])
            )

        deltas.append(
            100.0 * delta_sum / n
        )

    deltas.sort()

    return {
        "samples": BOOTSTRAP_SAMPLES,
        "seed": BOOTSTRAP_SEED,
        "lower_95_pp": percentile(
            deltas,
            0.025,
        ),
        "upper_95_pp": percentile(
            deltas,
            0.975,
        ),
    }


def load_ground_truth():
    with GT_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:
        rows = json.load(f)

    if not isinstance(rows, list):
        raise TypeError(
            "MER24 sample list must be a list."
        )

    if len(rows) != 150:
        raise ValueError(
            f"Expected 150 GT rows, got {len(rows)}."
        )

    ground_truth = {}

    for row in rows:
        sample_id = row.get("sample_id")
        answer = normalize_option_set(
            row.get("answer")
        )

        if not sample_id:
            raise ValueError(
                "Missing sample_id in GT."
            )

        if answer is None:
            raise ValueError(
                f"Invalid GT answer for {sample_id}."
            )

        if sample_id in ground_truth:
            raise ValueError(
                f"Duplicate GT ID: {sample_id}"
            )

        ground_truth[sample_id] = answer

    return ground_truth


def load_predictions():
    predictions = {}

    for condition, path in PREDICTION_FILES.items():
        actual_hash = file_sha256(path)
        expected_hash = EXPECTED_SHA256[condition]

        if actual_hash != expected_hash:
            raise RuntimeError(
                "Frozen prediction hash mismatch for "
                f"{condition}:\n"
                f"expected={expected_hash}\n"
                f"actual={actual_hash}"
            )

        with path.open(
            "r",
            encoding="utf-8",
        ) as f:
            rows = json.load(f)

        if not isinstance(rows, list):
            raise TypeError(
                f"{condition} predictions must be a list."
            )

        if len(rows) != 150:
            raise ValueError(
                f"{condition}: expected 150 rows, "
                f"got {len(rows)}."
            )

        condition_predictions = {}

        for row in rows:
            sample_id = row.get("id")

            prediction = normalize_option_set(
                row.get("prediction_set")
            )

            if not sample_id:
                raise ValueError(
                    f"{condition}: missing ID."
                )

            if sample_id in condition_predictions:
                raise ValueError(
                    f"{condition}: duplicate ID "
                    f"{sample_id}."
                )

            condition_predictions[sample_id] = (
                prediction
            )

        predictions[condition] = (
            condition_predictions
        )

    return predictions


def score_condition(
    gt,
    predictions,
    ordered_ids,
):
    exact_flags = []
    parsed_flags = []

    macro_precision = []
    macro_recall = []
    macro_f1 = []

    total_intersection = 0
    total_predicted = 0
    total_gt = 0

    prediction_cardinality = Counter()

    for sample_id in ordered_ids:
        gt_set = set(gt[sample_id])
        prediction = predictions.get(sample_id)

        parsed = prediction is not None
        parsed_flags.append(parsed)

        if not parsed:
            exact_flags.append(False)
            macro_precision.append(0.0)
            macro_recall.append(0.0)
            macro_f1.append(0.0)
            continue

        pred_set = set(prediction)

        prediction_cardinality[
            len(pred_set)
        ] += 1

        intersection = len(
            gt_set.intersection(pred_set)
        )

        precision = safe_div(
            intersection,
            len(pred_set),
        )

        recall = safe_div(
            intersection,
            len(gt_set),
        )

        f1 = safe_div(
            2.0 * precision * recall,
            precision + recall,
        )

        exact_flags.append(
            pred_set == gt_set
        )

        macro_precision.append(precision)
        macro_recall.append(recall)
        macro_f1.append(f1)

        total_intersection += intersection
        total_predicted += len(pred_set)
        total_gt += len(gt_set)

    n = len(ordered_ids)

    micro_precision = safe_div(
        total_intersection,
        total_predicted,
    )

    micro_recall = safe_div(
        total_intersection,
        total_gt,
    )

    micro_f1 = safe_div(
        2.0 * micro_precision * micro_recall,
        micro_precision + micro_recall,
    )

    return {
        "n": n,
        "parsed_count": sum(parsed_flags),
        "unparsed_count": (
            n - sum(parsed_flags)
        ),
        "parser_coverage_percent": (
            100.0 * sum(parsed_flags) / n
        ),
        "exact_match_correct": sum(exact_flags),
        "exact_match_accuracy_percent": (
            100.0 * sum(exact_flags) / n
        ),
        "macro_set_precision": (
            sum(macro_precision) / n
        ),
        "macro_set_recall": (
            sum(macro_recall) / n
        ),
        "macro_set_f1": (
            sum(macro_f1) / n
        ),
        "micro_set_precision": micro_precision,
        "micro_set_recall": micro_recall,
        "micro_set_f1": micro_f1,
        "prediction_cardinality": {
            str(key): value
            for key, value in sorted(
                prediction_cardinality.items()
            )
        },
        "_exact_flags": exact_flags,
        "_parsed_flags": parsed_flags,
    }


def compare_conditions(
    first_name,
    second_name,
    first_result,
    second_result,
):
    first_correct = first_result[
        "_exact_flags"
    ]

    second_correct = second_result[
        "_exact_flags"
    ]

    first_parsed = first_result[
        "_parsed_flags"
    ]

    second_parsed = second_result[
        "_parsed_flags"
    ]

    rescue = sum(
        (not a) and b
        for a, b in zip(
            first_correct,
            second_correct,
        )
    )

    harm = sum(
        a and (not b)
        for a, b in zip(
            first_correct,
            second_correct,
        )
    )

    both_correct = sum(
        a and b
        for a, b in zip(
            first_correct,
            second_correct,
        )
    )

    both_wrong = sum(
        (not a) and (not b)
        for a, b in zip(
            first_correct,
            second_correct,
        )
    )

    both_parsed_indices = [
        i
        for i, (a, b) in enumerate(
            zip(first_parsed, second_parsed)
        )
        if a and b
    ]

    both_parsed_first_correct = sum(
        first_correct[i]
        for i in both_parsed_indices
    )

    both_parsed_second_correct = sum(
        second_correct[i]
        for i in both_parsed_indices
    )

    both_parsed_n = len(
        both_parsed_indices
    )

    return {
        "comparison": (
            f"{first_name}_vs_{second_name}"
        ),
        "n": len(first_correct),
        "first_accuracy_percent": (
            100.0
            * sum(first_correct)
            / len(first_correct)
        ),
        "second_accuracy_percent": (
            100.0
            * sum(second_correct)
            / len(second_correct)
        ),
        "delta_second_minus_first_pp": (
            100.0
            * (
                sum(second_correct)
                - sum(first_correct)
            )
            / len(first_correct)
        ),
        "rescue": rescue,
        "harm": harm,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "mcnemar_exact_two_sided_p": (
            exact_mcnemar_p(
                rescue,
                harm,
            )
        ),
        "bootstrap_95_ci": (
            bootstrap_accuracy_delta(
                first_correct,
                second_correct,
            )
        ),
        "both_parsed": {
            "n": both_parsed_n,
            "first_correct": (
                both_parsed_first_correct
            ),
            "second_correct": (
                both_parsed_second_correct
            ),
            "first_accuracy_percent": (
                100.0
                * both_parsed_first_correct
                / both_parsed_n
                if both_parsed_n
                else None
            ),
            "second_accuracy_percent": (
                100.0
                * both_parsed_second_correct
                / both_parsed_n
                if both_parsed_n
                else None
            ),
            "delta_second_minus_first_pp": (
                100.0
                * (
                    both_parsed_second_correct
                    - both_parsed_first_correct
                )
                / both_parsed_n
                if both_parsed_n
                else None
            ),
        },
    }


def clean_condition_result(result):
    return {
        key: value
        for key, value in result.items()
        if not key.startswith("_")
    }


def main():
    gt = load_ground_truth()
    predictions = load_predictions()

    ordered_ids = sorted(gt)

    gt_id_set = set(gt)

    for condition, condition_predictions in (
        predictions.items()
    ):
        prediction_id_set = set(
            condition_predictions
        )

        if prediction_id_set != gt_id_set:
            missing = sorted(
                gt_id_set - prediction_id_set
            )

            extra = sorted(
                prediction_id_set - gt_id_set
            )

            raise RuntimeError(
                f"{condition} ID mismatch. "
                f"missing={missing}, extra={extra}"
            )

    gt_cardinality = Counter(
        len(value)
        for value in gt.values()
    )

    expected_gt_cardinality = {
        1: 65,
        2: 53,
        3: 28,
        4: 4,
    }

    if dict(
        sorted(gt_cardinality.items())
    ) != expected_gt_cardinality:
        raise RuntimeError(
            "Unexpected GT cardinality: "
            f"{dict(gt_cardinality)}"
        )

    scored = {}

    for condition, condition_predictions in (
        predictions.items()
    ):
        scored[condition] = score_condition(
            gt,
            condition_predictions,
            ordered_ids,
        )

    comparisons = {
        "A_vs_C_primary": compare_conditions(
            "A_baseline",
            "C_emotion",
            scored["A_baseline"],
            scored["C_emotion"],
        ),
        "A_vs_B_ablation": compare_conditions(
            "A_baseline",
            "B_generic",
            scored["A_baseline"],
            scored["B_generic"],
        ),
        "B_vs_C_ablation": compare_conditions(
            "B_generic",
            "C_emotion",
            scored["B_generic"],
            scored["C_emotion"],
        ),
    }

    report = {
        "dataset": "MER24",
        "n": len(gt),
        "primary_metric": (
            "Exact Match on normalized option sets"
        ),
        "metric_note": (
            "Used as the frozen planned primary metric; "
            "not labeled official unless confirmed against "
            "the MER24 official evaluator."
        ),
        "prediction_hashes_verified": True,
        "gt_cardinality": {
            str(key): value
            for key, value in sorted(
                gt_cardinality.items()
            )
        },
        "conditions": {
            condition: clean_condition_result(
                result
            )
            for condition, result in scored.items()
        },
        "comparisons": comparisons,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 100)
    print("MER24 S08 — FROZEN A/B/C SCORING")
    print("=" * 100)
    print("Samples:", len(gt))
    print(
        "GT cardinality:",
        dict(sorted(gt_cardinality.items())),
    )
    print(
        "Prediction hashes verified: YES"
    )

    for condition, result in scored.items():
        clean = clean_condition_result(
            result
        )

        print("-" * 100)
        print("Condition:", condition)
        print(
            "Exact Match:",
            f"{clean['exact_match_correct']}/"
            f"{clean['n']} = "
            f"{clean['exact_match_accuracy_percent']:.4f}%",
        )
        print(
            "Parser coverage:",
            f"{clean['parser_coverage_percent']:.4f}%",
        )
        print(
            "Macro P/R/F1:",
            f"{clean['macro_set_precision']:.6f} / "
            f"{clean['macro_set_recall']:.6f} / "
            f"{clean['macro_set_f1']:.6f}",
        )
        print(
            "Micro P/R/F1:",
            f"{clean['micro_set_precision']:.6f} / "
            f"{clean['micro_set_recall']:.6f} / "
            f"{clean['micro_set_f1']:.6f}",
        )
        print(
            "Prediction cardinality:",
            clean["prediction_cardinality"],
        )

    for label, comparison in comparisons.items():
        print("-" * 100)
        print(label)
        print(
            "Delta:",
            f"{comparison['delta_second_minus_first_pp']:.4f} pp",
        )
        print(
            "Rescue / Harm:",
            comparison["rescue"],
            "/",
            comparison["harm"],
        )
        print(
            "McNemar exact p:",
            comparison[
                "mcnemar_exact_two_sided_p"
            ],
        )
        print(
            "Bootstrap 95% CI:",
            "["
            f"{comparison['bootstrap_95_ci']['lower_95_pp']:.4f}, "
            f"{comparison['bootstrap_95_ci']['upper_95_pp']:.4f}"
            "] pp",
        )
        print(
            "Both-parsed:",
            comparison["both_parsed"],
        )

    print("-" * 100)
    print("Output:", OUTPUT_PATH)
    print("=" * 100)


if __name__ == "__main__":
    main()
