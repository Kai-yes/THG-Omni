#!/usr/bin/env python3
"""Leakage-controlled IntentBench graph-control scoring."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = _thg.ROOT
SCRIPT_ROOT = ROOT / "scripts/intentbench"

if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

import S21_score_frozen_intentbench as s21



PREDICTION_PATHS = {
    "frozen": (
        ROOT / "outputs/intentbench/s20_matched_inference/"
        "formal_v1/frozen_2688.json"
    ),
    "task_lora": (
        ROOT / "outputs/intentbench/s31t_matched_inference_v1/"
        "formal_v1/task_lora_2688.json"
    ),
    "task_lora_with_graph": (
        ROOT / "outputs/intentbench/s31t_matched_inference_v1/"
        "formal_v1/task_lora_with_graph_2688.json"
    ),
    "graph_sft_no_graph": (
        ROOT / "outputs/intentbench/s31t_matched_inference_v1/"
        "formal_v1/graph_sft_no_graph_2688.json"
    ),
    "graph_sft_with_graph": (
        ROOT / "outputs/intentbench/s31t_matched_inference_v1/"
        "formal_v1/graph_sft_with_graph_2688.json"
    ),
    "graph_sft_shuffled_graph": (
        ROOT / "outputs/intentbench/"
        "s31v_shuffled_graph_inference_v1/formal_v1/"
        "graph_sft_shuffled_graph_2688.json"
    ),
}

EXPECTED_ROW_CONDITIONS = {
    "frozen": "frozen",
    "task_lora": "task_lora",
    "task_lora_with_graph": "task_lora_with_graph",
    "graph_sft_no_graph": "graph_sft_no_graph",
    "graph_sft_with_graph": "graph_sft_with_graph",
    "graph_sft_shuffled_graph": "graph_sft_shuffled_graph",
}

EXPECTED_GRAPH_FLAGS = {
    "frozen": False,
    "task_lora": False,
    "task_lora_with_graph": True,
    "graph_sft_no_graph": False,
    "graph_sft_with_graph": True,
    "graph_sft_shuffled_graph": True,
}

BEST_GRAPH_ADAPTER = (
    ROOT
    / "outputs/training/"
      "s31l_positive_graph_sft_lora_v1/"
      "best_adapter_epoch_03"
).resolve()

TASK_ADAPTER = (
    ROOT
    / "outputs/training/"
      "s31m_step_matched_task_lora_v1/"
      "task_lora/adapter"
).resolve()


COMPARISON_PAIRS = [
    (
        "frozen",
        "task_lora",
        "frozen_to_task_lora",
    ),
    (
        "task_lora",
        "task_lora_with_graph",
        "task_lora_graph_utilization",
    ),
    (
        "graph_sft_no_graph",
        "graph_sft_with_graph",
        "graph_sft_graph_utilization",
    ),
    (
        "graph_sft_shuffled_graph",
        "graph_sft_with_graph",
        "correct_graph_vs_shuffled_graph",
    ),
    (
        "graph_sft_no_graph",
        "graph_sft_shuffled_graph",
        "shuffled_graph_vs_no_graph",
    ),
    (
        "task_lora",
        "graph_sft_with_graph",
        "matched_task_to_full_method",
    ),
    (
        "frozen",
        "graph_sft_with_graph",
        "frozen_to_full_method",
    ),
]


def resolve_path(value):
    if value in (None, ""):
        return None

    path = Path(str(value))
    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def validate_prediction_protocol(
    condition,
    rows,
):
    expected_condition = EXPECTED_ROW_CONDITIONS[condition]
    expected_graph = EXPECTED_GRAPH_FLAGS[condition]

    row_conditions = {
        row.get("condition")
        for row in rows
    }
    if row_conditions != {expected_condition}:
        raise RuntimeError(
            f"{condition} row condition mismatch: "
            f"{row_conditions}"
        )

    graph_flags = {
        (row.get("protocol") or {}).get("graph_supplied")
        for row in rows
    }
    if graph_flags != {expected_graph}:
        raise RuntimeError(
            f"{condition} graph flag mismatch: "
            f"{graph_flags}"
        )

    graph_hashes = [
        row.get("graph_sha256")
        for row in rows
    ]

    if expected_graph:
        if not all(graph_hashes):
            raise RuntimeError(
                f"{condition} contains missing graph hashes"
            )
    elif any(value is not None for value in graph_hashes):
        raise RuntimeError(
            f"{condition} unexpectedly contains graph hashes"
        )

    adapter_values = {
        resolve_path(
            (row.get("protocol") or {}).get("adapter_path")
        )
        for row in rows
    }

    if condition == "frozen":
        if adapter_values != {None}:
            raise RuntimeError(
                f"Frozen condition uses adapter: {adapter_values}"
            )
    elif condition in {"task_lora", "task_lora_with_graph"}:
        if adapter_values != {TASK_ADAPTER}:
            raise RuntimeError(
                f"Task adapter mismatch: {adapter_values}"
            )
    else:
        if adapter_values != {BEST_GRAPH_ADAPTER}:
            raise RuntimeError(
                f"Graph-SFT adapter mismatch: {adapter_values}"
            )


def score_condition(
    rows,
    reference_ids,
    gold,
    metadata,
):
    row_by_id = {
        s21.sample_id(row): row
        for row in rows
    }

    scores = {}
    exacts = {}
    social_correct = defaultdict(list)
    emer_f1 = []
    emer_precision = []
    emer_recall = []
    emer_exact = []
    mdpe_correct = []

    for sid in reference_ids:
        row = row_by_id[sid]
        dataset = metadata[sid]["dataset"]
        target = gold[sid]

        if dataset == "Socialiq":
            pred = s21.normalize_letters(
                row.get("prediction_set")
            )
            correct = float(pred == target)

            question_type = metadata[sid]["social_type"]
            if question_type not in s21.SOCIAL_TYPES:
                question_type = "other"

            social_correct[question_type].append(correct)
            scores[sid] = correct
            exacts[sid] = correct

        elif dataset == "EMER":
            pred = s21.normalize_letters(
                row.get("prediction_set")
            )
            score = s21.f1_set(pred, target)
            exact = float(pred == target)

            emer_f1.append(score)
            emer_precision.append(
                s21.precision_set(pred, target)
            )
            emer_recall.append(
                s21.recall_set(pred, target)
            )
            emer_exact.append(exact)

            scores[sid] = score
            exacts[sid] = exact

        elif dataset == "MDPE":
            pred = s21.normalize_yes_no(
                row.get("prediction")
            )
            correct = float(pred == target)

            mdpe_correct.append(correct)
            scores[sid] = correct
            exacts[sid] = correct

        else:
            raise RuntimeError(
                f"Unexpected dataset: {dataset}"
            )

    social_by_type = {
        key: (
            100.0
            * sum(social_correct[key])
            / len(social_correct[key])
        )
        for key in s21.SOCIAL_TYPES
    }

    social_all = [
        scores[sid]
        for sid in reference_ids
        if metadata[sid]["dataset"] == "Socialiq"
    ]

    benchmark_scores = [
        scores[sid]
        for sid in reference_ids
    ]

    eight_columns = [
        social_by_type[key]
        for key in s21.SOCIAL_TYPES
    ]
    eight_columns.extend([
        100.0 * sum(emer_f1) / len(emer_f1),
        100.0 * sum(mdpe_correct) / len(mdpe_correct),
    ])

    metrics = {
        "social_iq": {
            "n": len(social_all),
            "accuracy_percent": (
                100.0
                * sum(social_all)
                / len(social_all)
            ),
            "accuracy_by_question_type_percent": (
                social_by_type
            ),
            "counts_by_question_type": {
                key: len(social_correct[key])
                for key in s21.SOCIAL_TYPES
            },
        },
        "emer": {
            "n": len(emer_f1),
            "sample_f1_percent": (
                100.0 * sum(emer_f1) / len(emer_f1)
            ),
            "sample_precision_percent": (
                100.0
                * sum(emer_precision)
                / len(emer_precision)
            ),
            "sample_recall_percent": (
                100.0
                * sum(emer_recall)
                / len(emer_recall)
            ),
            "exact_match_percent": (
                100.0
                * sum(emer_exact)
                / len(emer_exact)
            ),
        },
        "mdpe": {
            "n": len(mdpe_correct),
            "accuracy_percent": (
                100.0
                * sum(mdpe_correct)
                / len(mdpe_correct)
            ),
        },
        "intentbench": {
            "n": len(benchmark_scores),
            "sample_weighted_score_percent": (
                100.0
                * sum(benchmark_scores)
                / len(benchmark_scores)
            ),
            "eight_column_macro_average_percent": (
                sum(eight_columns) / len(eight_columns)
            ),
        },
    }

    return metrics, scores, exacts


def paired_comparison(
    first,
    second,
    reference_ids,
    metadata,
    per_sample_scores,
    per_sample_exact,
    bootstrap,
    seed,
):
    blocks = {}

    for dataset in (
        "Socialiq",
        "EMER",
        "MDPE",
        "ALL",
    ):
        ids = [
            sid
            for sid in reference_ids
            if (
                dataset == "ALL"
                or metadata[sid]["dataset"] == dataset
            )
        ]

        first_scores = [
            per_sample_scores[first][sid]
            for sid in ids
        ]
        second_scores = [
            per_sample_scores[second][sid]
            for sid in ids
        ]

        first_exact = [
            per_sample_exact[first][sid]
            for sid in ids
        ]
        second_exact = [
            per_sample_exact[second][sid]
            for sid in ids
        ]

        rescue = sum(
            a == 0.0 and b == 1.0
            for a, b in zip(first_exact, second_exact)
        )
        harm = sum(
            a == 1.0 and b == 0.0
            for a, b in zip(first_exact, second_exact)
        )

        same_prediction = sum(
            per_sample_scores[first][sid]
            == per_sample_scores[second][sid]
            for sid in ids
        )

        blocks[dataset] = {
            "n": len(ids),
            "mean_score_first_percent": (
                100.0
                * sum(first_scores)
                / len(first_scores)
            ),
            "mean_score_second_percent": (
                100.0
                * sum(second_scores)
                / len(second_scores)
            ),
            "delta_second_minus_first_pp": (
                100.0
                * (
                    sum(second_scores)
                    - sum(first_scores)
                )
                / len(first_scores)
            ),
            "bootstrap_95_ci_pp": (
                s21.bootstrap_delta(
                    first_scores,
                    second_scores,
                    bootstrap,
                    seed,
                )
            ),
            "exact_match_rescue": rescue,
            "exact_match_harm": harm,
            "mcnemar_exact_p": (
                s21.exact_mcnemar_p(rescue, harm)
            ),
            "same_sample_score_count": same_prediction,
            "same_sample_score_percent": (
                100.0
                * same_prediction
                / len(ids)
            ),
        }

    return blocks


def main(args):
    prediction_hashes = {}
    predictions = {}

    # Prediction files and protocols are verified before GT is opened.
    for condition, path in PREDICTION_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(path)

        prediction_hashes[condition] = s21.sha256(path)
        rows = s21.load_json(path)

        if not isinstance(rows, list) or len(rows) != 2688:
            raise RuntimeError(
                f"{condition} expected 2688 rows"
            )

        validate_prediction_protocol(condition, rows)
        predictions[condition] = rows

    if (
        prediction_hashes["frozen"]
        != s21.EXPECTED_PREDICTION_HASHES["frozen"]
    ):
        raise RuntimeError(
            "Frozen prediction hash changed"
        )

    reference_ids = [
        s21.sample_id(row)
        for row in predictions["frozen"]
    ]

    if (
        len(reference_ids) != 2688
        or len(set(reference_ids)) != 2688
    ):
        raise RuntimeError(
            "Frozen IDs are not 2688 unique values"
        )

    for condition, rows in predictions.items():
        ids = [
            s21.sample_id(row)
            for row in rows
        ]
        if ids != reference_ids:
            raise RuntimeError(
                f"Prediction ID order mismatch: {condition}"
            )

    qa_path = Path(args.qa)
    manifest_path = Path(args.manifest)

    if s21.sha256(qa_path) != s21.EXPECTED_QA_HASH:
        raise RuntimeError("qa.json hash mismatch")

    # GT is opened only after all prediction files are frozen.
    qa_rows = s21.load_json(qa_path)
    manifest_rows = s21.resolve_manifest_rows(
        s21.load_json(manifest_path)
    )

    manifest_by_id = {
        row.get("sample_id", row.get("id")): row
        for row in manifest_rows
    }

    if len(qa_rows) != 2689:
        raise RuntimeError(
            f"Expected 2689 QA rows, got {len(qa_rows)}"
        )

    gold = {}
    metadata = {}

    for sid in reference_ids:
        if sid not in manifest_by_id:
            raise RuntimeError(
                f"Missing manifest ID: {sid}"
            )

        item = manifest_by_id[sid]
        index = item.get("original_row_index")

        if (
            not isinstance(index, int)
            or not 0 <= index < len(qa_rows)
        ):
            raise RuntimeError(
                f"Invalid original row index: {sid}"
            )

        source_row = qa_rows[index]
        dataset = item.get(
            "source",
            item.get(
                "dataset",
                source_row.get("source"),
            ),
        )

        if dataset != source_row.get("source"):
            raise RuntimeError(
                f"Dataset mismatch: {sid}"
            )

        if dataset in {"Socialiq", "EMER"}:
            gold[sid] = s21.normalize_letters(
                source_row.get("answer")
            )
        elif dataset == "MDPE":
            gold[sid] = s21.normalize_yes_no(
                source_row.get("answer")
            )
        else:
            raise RuntimeError(
                f"Unexpected dataset: {dataset}"
            )

        metadata[sid] = {
            "dataset": dataset,
            "social_type": str(
                source_row.get("Type", "other")
            ).strip().lower(),
        }

    counts = Counter(
        metadata[sid]["dataset"]
        for sid in reference_ids
    )

    if dict(counts) != s21.EXPECTED_COUNTS:
        raise RuntimeError(
            f"Unexpected dataset counts: {dict(counts)}"
        )

    metrics = {}
    per_sample_scores = {}
    per_sample_exact = {}

    for condition, rows in predictions.items():
        (
            metrics[condition],
            per_sample_scores[condition],
            per_sample_exact[condition],
        ) = score_condition(
            rows,
            reference_ids,
            gold,
            metadata,
        )

    comparisons = {}

    for first, second, label in COMPARISON_PAIRS:
        comparisons[label] = paired_comparison(
            first,
            second,
            reference_ids,
            metadata,
            per_sample_scores,
            per_sample_exact,
            args.bootstrap,
            args.seed,
        )

    result = {
        "protocol": (
            "S31U matched four-condition "
            "IntentBench scoring v1"
        ),
        "prediction_hashes_verified_before_gt": True,
        "prediction_hashes": prediction_hashes,
        "qa_hash_verified": True,
        "scored_sample_count": 2688,
        "excluded_sample_id": "IntentBench_002675",
        "dataset_counts": dict(counts),
        "metrics": metrics,
        "paired_comparisons": comparisons,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print("=" * 108)
    print("S31U MATCHED GRAPH-SFT SCORING")
    print("=" * 108)
    print("Prediction files verified before GT: YES")
    print("QA hash verified: YES")
    print("Scored samples: 2688")
    print("Dataset counts:", dict(counts))

    for condition in PREDICTION_PATHS:
        current = metrics[condition]

        print("-" * 108)
        print("Condition:", condition)
        print(
            "Social-IQ accuracy: %.4f%%"
            % current["social_iq"]["accuracy_percent"]
        )
        print(
            "EMER sample F1: %.4f%%"
            % current["emer"]["sample_f1_percent"]
        )
        print(
            "EMER exact match: %.4f%%"
            % current["emer"]["exact_match_percent"]
        )
        print(
            "MDPE accuracy: %.4f%%"
            % current["mdpe"]["accuracy_percent"]
        )
        print(
            "IntentBench sample-weighted score: %.4f%%"
            % current["intentbench"][
                "sample_weighted_score_percent"
            ]
        )
        print(
            "IntentBench 8-column macro average: %.4f%%"
            % current["intentbench"][
                "eight_column_macro_average_percent"
            ]
        )

    for label, blocks in comparisons.items():
        print("-" * 108)
        print("Comparison:", label)

        for dataset in (
            "Socialiq",
            "EMER",
            "MDPE",
            "ALL",
        ):
            value = blocks[dataset]

            print(
                dataset,
                "delta=%.4f pp"
                % value["delta_second_minus_first_pp"],
                "CI=[%.4f, %.4f]"
                % tuple(value["bootstrap_95_ci_pp"]),
                "rescue/harm=%d/%d"
                % (
                    value["exact_match_rescue"],
                    value["exact_match_harm"],
                ),
                "McNemar p=%.8f"
                % value["mcnemar_exact_p"],
            )

    print("-" * 108)
    print("Output:", output_path.resolve())
    print("FINAL_AUDIT: PASS")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        default=str(
            ROOT
            / "outputs/intentbench/"
              "s18_frozen_manifest/"
              "intentbench_s18_inference_safe_2689.json"
        ),
    )
    parser.add_argument(
        "--qa",
        default=(
            str(_thg.INTENT / 'videos/qa.json')
        ),
    )
    parser.add_argument(
        "--output",
        default=str(
            ROOT
            / "outputs/intentbench/"
              "s31w_graph_controls_scoring_v1/"
              "s31u_metrics.json"
        ),
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10000,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260923,
    )

    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
