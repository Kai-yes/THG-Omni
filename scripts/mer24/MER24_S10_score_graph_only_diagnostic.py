#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = _thg.ROOT

S08_PATH = (
    ROOT
    / "scripts/mer24/"
    "MER24_S08_score_frozen_predictions.py"
)

FILES = {
    "T_text_only": (
        ROOT
        / "outputs/mer24/"
        "s09_graph_only_diagnostic/formal_v1/"
        "text_only_150.json"
    ),
    "G_graph_only": (
        ROOT
        / "outputs/mer24/"
        "s09_graph_only_diagnostic/formal_v1/"
        "graph_only_150.json"
    ),
}

EXPECTED_HASHES = {
    "T_text_only":
        "0e25ca82dd41c48cfef09da9602b3c5e0"
        "b5d46d0c5015b9e22a0d29e188118a1",

    "G_graph_only":
        "8e8b7cbdd596335d50e21cefbd3e8177"
        "b4c7c3c0df53d5ff41b714fc71d67fab",
}

OUTPUT_PATH = (
    ROOT
    / "outputs/mer24/"
    "s10_graph_only_scoring/"
    "mer24_s10_text_vs_graph_metrics.json"
)


def import_s08():
    spec = importlib.util.spec_from_file_location(
        "mer24_s08",
        S08_PATH,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_prediction_file(
    name,
    path,
    expected_hash,
):
    actual_hash = sha256(
        path
    )

    if actual_hash != expected_hash:
        raise RuntimeError(
            f"Hash mismatch for {name}:\n"
            f"expected={expected_hash}\n"
            f"actual={actual_hash}"
        )

    rows = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if (
        not isinstance(rows, list)
        or len(rows) != 150
    ):
        raise RuntimeError(
            f"{name}: invalid prediction file."
        )

    predictions = {}

    for row in rows:
        sample_id = row.get(
            "id"
        )

        prediction = S08.normalize_option_set(
            row.get(
                "prediction_set"
            )
        )

        if not sample_id:
            raise RuntimeError(
                f"{name}: missing ID."
            )

        if sample_id in predictions:
            raise RuntimeError(
                f"{name}: duplicate ID {sample_id}."
            )

        predictions[sample_id] = prediction

    return predictions


S08 = import_s08()


def main():
    gt = S08.load_ground_truth()
    ordered_ids = sorted(
        gt
    )

    predictions = {}

    for name, path in FILES.items():
        predictions[name] = (
            load_prediction_file(
                name,
                path,
                EXPECTED_HASHES[name],
            )
        )

        if set(predictions[name]) != set(gt):
            raise RuntimeError(
                f"{name}: prediction/GT IDs mismatch."
            )

    scored = {}

    for name in (
        "T_text_only",
        "G_graph_only",
    ):
        scored[name] = (
            S08.score_condition(
                gt,
                predictions[name],
                ordered_ids,
            )
        )

    comparison = S08.compare_conditions(
        "T_text_only",
        "G_graph_only",
        scored["T_text_only"],
        scored["G_graph_only"],
    )

    clean = {
        name:
            S08.clean_condition_result(
                result
            )
        for name, result in scored.items()
    }

    official_style = {}

    for name, result in clean.items():
        set_accuracy = result[
            "macro_set_precision"
        ]

        set_recall = result[
            "macro_set_recall"
        ]

        official_style[name] = {
            "set_level_accuracy":
                set_accuracy,

            "set_level_recall":
                set_recall,

            "average_score":
                (
                    set_accuracy
                    + set_recall
                ) / 2.0,
        }

    report = {
        "dataset":
            "MER24",

        "experiment":
            "post-S08 graph-only diagnostic",

        "untouched_test":
            False,

        "matched_conditions": {
            "T_text_only":
                "Question + options",

            "G_graph_only":
                "Question + options + S06-v2 graph",
        },

        "raw_video_used":
            False,

        "raw_audio_used":
            False,

        "prediction_hashes_verified":
            True,

        "conditions":
            clean,

        "mer_ov_style":
            official_style,

        "comparison":
            comparison,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 100)
    print(
        "MER24 S10 — TEXT-ONLY VS GRAPH-ONLY"
    )
    print("=" * 100)
    print(
        "Prediction hashes verified: YES"
    )
    print(
        "Raw video/audio used: NO / NO"
    )
    print(
        "Post-S08 diagnostic: YES"
    )

    for name in (
        "T_text_only",
        "G_graph_only",
    ):
        result = clean[name]
        official = official_style[name]

        print("-" * 100)
        print("Condition:", name)
        print(
            "Exact Match:",
            f"{result['exact_match_correct']}/"
            f"{result['n']} = "
            f"{result['exact_match_accuracy_percent']:.4f}%",
        )
        print(
            "Set accuracy:",
            f"{official['set_level_accuracy']:.6f}",
        )
        print(
            "Set recall:",
            f"{official['set_level_recall']:.6f}",
        )
        print(
            "MER-OV-style average:",
            f"{official['average_score']:.6f}",
        )
        print(
            "Macro set F1:",
            f"{result['macro_set_f1']:.6f}",
        )
        print(
            "Micro set F1:",
            f"{result['micro_set_f1']:.6f}",
        )
        print(
            "Prediction cardinality:",
            result["prediction_cardinality"],
        )

    print("-" * 100)
    print(
        "Primary diagnostic comparison: T -> G"
    )
    print(
        "Exact-Match delta:",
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
    print("-" * 100)
    print("Output:", OUTPUT_PATH)
    print("=" * 100)


if __name__ == "__main__":
    main()
