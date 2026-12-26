import thg_paths as _thg

import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/intentbench"

spec = importlib.util.spec_from_file_location(
    "s21",
    ROOT / "scripts/intentbench/S21_score_frozen_intentbench.py"
)
s21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s21)

PREDICTIONS = {
    "no_graph": BASE /
        "s31ae_final_model_no_graph_inference_v1"
        "/formal_v1/s31y_no_graph_2688.json",

    "full_graph": BASE /
        "s31ac_full_predicted_graph_inference_v1"
        "/formal_v1/s31y_correct_graph_2688.json",

    "plain_text": BASE /
        "s31ap_plain_text_inference_v1"
        "/formal_v1/s31y_correct_graph_2688.json",

    "geometry_only": BASE /
        "s31aq_geometry_only_inference_v1"
        "/smoke/s31y_correct_graph_2688.json",

    "semantic_only": BASE /
        "s31ar_semantic_only_inference_v1"
        "/smoke/s31y_correct_graph_2688.json",
}

MANIFEST = BASE / (
    "s18_frozen_manifest/"
    "intentbench_s18_inference_safe_2689.json"
)

QA = _thg.INTENT / 'videos/qa.json'

OUT = BASE / "s31au_evidence_ablation_scoring_v1"
OUT.mkdir(parents=True, exist_ok=True)

# Load the five prediction files.
predictions = {}

for name, path in PREDICTIONS.items():
    rows = json.loads(path.read_text(encoding="utf-8"))
    predictions[name] = {
        s21.sample_id(row): row for row in rows
    }

reference_ids = list(predictions["full_graph"])

if len(reference_ids) != 2688:
    raise ValueError("Expected 2688 Full Graph predictions")

reference_set = set(reference_ids)

for name, rows in predictions.items():
    if len(rows) != 2688 or set(rows) != reference_set:
        raise ValueError(f"Prediction IDs mismatch: {name}")

# Open ground truth only in the scoring stage.
if s21.sha256(QA) != s21.EXPECTED_QA_HASH:
    raise ValueError("QA source hash mismatch")

qa_rows = json.loads(QA.read_text(encoding="utf-8"))
manifest_rows = s21.resolve_manifest_rows(
    json.loads(MANIFEST.read_text(encoding="utf-8"))
)

manifest = {
    s21.sample_id(row): row
    for row in manifest_rows
}

gold = {}
dataset_of = {}
type_of = {}

for sid in reference_ids:
    item = manifest[sid]
    source = qa_rows[item["original_row_index"]]

    dataset = item.get("source", item.get("dataset"))
    if dataset != source["source"]:
        raise ValueError(f"Dataset mismatch: {sid}")

    dataset_of[sid] = dataset
    type_of[sid] = str(
        source.get("Type", "other")
    ).strip().lower()

    if dataset in ("Socialiq", "EMER"):
        gold[sid] = s21.normalize_letters(source["answer"])
    else:
        gold[sid] = s21.normalize_yes_no(source["answer"])

counts = Counter(dataset_of.values())

if dict(counts) != s21.EXPECTED_COUNTS:
    raise ValueError(f"Unexpected dataset counts: {counts}")


# Invalid or empty model predictions receive zero credit.
# Ground-truth normalization remains unchanged.
invalid_options = Counter()
invalid_examples = []

def normalize_predicted_letters(raw, condition, sid, dataset):
    try:
        return s21.normalize_letters(raw)
    except RuntimeError:
        invalid_options[(condition, dataset)] += 1
        if len(invalid_examples) < 20:
            invalid_examples.append({
                "condition": condition,
                "dataset": dataset,
                "sample_id": sid,
                "prediction_set": raw,
            })
        return ()

scores = {}
exacts = {}
metrics = {}

for name, predictions_by_id in predictions.items():
    sample_scores = {}
    sample_exacts = {}

    social_types = defaultdict(list)
    emer_f1 = []
    emer_precision = []
    emer_recall = []
    mdpe_accuracy = []

    for sid in reference_ids:
        row = predictions_by_id[sid]
        dataset = dataset_of[sid]
        target = gold[sid]

        if dataset == "Socialiq":
            pred = normalize_predicted_letters(
                row.get("prediction_set"), name, sid, dataset
            )
            value = float(pred == target)

            question_type = type_of[sid]
            if question_type not in s21.SOCIAL_TYPES:
                question_type = "other"

            social_types[question_type].append(value)

        elif dataset == "EMER":
            pred = normalize_predicted_letters(
                row.get("prediction_set"), name, sid, dataset
            )
            value = s21.f1_set(pred, target)

            emer_f1.append(value)
            emer_precision.append(
                s21.precision_set(pred, target)
            )
            emer_recall.append(
                s21.recall_set(pred, target)
            )

        else:
            pred = s21.normalize_yes_no(
                row["prediction"]
            )
            value = float(pred == target)
            mdpe_accuracy.append(value)

        sample_scores[sid] = value
        sample_exacts[sid] = float(pred == target)

    social_values = [
        sample_scores[sid] for sid in reference_ids
        if dataset_of[sid] == "Socialiq"
    ]

    social_accuracy = 100 * sum(social_values) / len(social_values)
    emer_score = 100 * sum(emer_f1) / len(emer_f1)
    mdpe_score = 100 * sum(mdpe_accuracy) / len(mdpe_accuracy)

    by_type = {
        t: 100 * sum(social_types[t]) / len(social_types[t])
        for t in s21.SOCIAL_TYPES
    }

    macro = (
        sum(by_type.values()) + emer_score + mdpe_score
    ) / 8

    weighted = (
        100 * sum(sample_scores.values())
        / len(sample_scores)
    )

    metrics[name] = {
        "social_iq_accuracy_percent": social_accuracy,
        "social_iq_by_type_percent": by_type,
        "emer_sample_f1_percent": emer_score,
        "emer_sample_precision_percent":
            100 * sum(emer_precision) / len(emer_precision),
        "emer_sample_recall_percent":
            100 * sum(emer_recall) / len(emer_recall),
        "mdpe_accuracy_percent": mdpe_score,
        "sample_weighted_percent": weighted,
        "eight_column_macro_percent": macro,
    }

    scores[name] = sample_scores
    exacts[name] = sample_exacts

# Same S31Y model, matched-sample comparisons.
pairs = [
    ("no_graph", "full_graph"),
    ("plain_text", "full_graph"),
    ("geometry_only", "full_graph"),
    ("semantic_only", "full_graph"),
]

comparisons = {}

for first, second in pairs:
    label = f"{second}_minus_{first}"
    comparisons[label] = {}

    for dataset in ("Socialiq", "EMER", "MDPE", "ALL"):
        ids = [
            sid for sid in reference_ids
            if dataset == "ALL"
            or dataset_of[sid] == dataset
        ]

        a = [scores[first][sid] for sid in ids]
        b = [scores[second][sid] for sid in ids]

        delta = 100 * (
            sum(b) - sum(a)
        ) / len(ids)

        ci = s21.bootstrap_delta(
            a, b, iterations=10000, seed=20260904
        )

        result = {
            "n": len(ids),
            "delta_pp": delta,
            "bootstrap_95_ci_pp": ci,
        }

        # McNemar is reported for the binary accuracy tasks.
        if dataset in ("Socialiq", "MDPE"):
            rescue = sum(
                exacts[first][sid] == 0
                and exacts[second][sid] == 1
                for sid in ids
            )
            harm = sum(
                exacts[first][sid] == 1
                and exacts[second][sid] == 0
                for sid in ids
            )

            result["rescued"] = rescue
            result["harmed"] = harm
            result["mcnemar_p"] = s21.exact_mcnemar_p(
                rescue, harm
            )

        comparisons[label][dataset] = result

result = {
    "protocol": "S31AU matched evidence ablation scoring",
    "model": "S31Y",
    "sample_count": 2688,
    "dataset_counts": dict(counts),
    "metrics": metrics,
    "paired_comparisons": comparisons,
    "prediction_files": {
        name: str(path)
        for name, path in PREDICTIONS.items()
    },
}


result["invalid_option_predictions"] = {
    f"{condition}/{dataset}": count
    for (condition, dataset), count in invalid_options.items()
}
result["invalid_option_examples"] = invalid_examples

print("INVALID OPTION PREDICTIONS:")
print(dict(invalid_options))
print("Examples:", invalid_examples[:10])

output = OUT / "s31au_metrics.json"
output.write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 80)
print("S31AU EVIDENCE ABLATION RESULTS")
print("=" * 80)

print(
    f"{'Condition':<17}"
    f"{'Social-IQ':>12}"
    f"{'EMER F1':>12}"
    f"{'MDPE':>12}"
    f"{'Weighted':>12}"
    f"{'Macro-8':>12}"
)

for name, m in metrics.items():
    print(
        f"{name:<17}"
        f"{m['social_iq_accuracy_percent']:>12.2f}"
        f"{m['emer_sample_f1_percent']:>12.2f}"
        f"{m['mdpe_accuracy_percent']:>12.2f}"
        f"{m['sample_weighted_percent']:>12.2f}"
        f"{m['eight_column_macro_percent']:>12.2f}"
    )

print("\nPAIRED COMPARISONS")
for label, blocks in comparisons.items():
    print("\n", label)
    for dataset, x in blocks.items():
        lo, hi = x["bootstrap_95_ci_pp"]
        print(
            f"  {dataset:<9}"
            f" delta={x['delta_pp']:+.3f} pp"
            f" 95% CI=[{lo:+.3f}, {hi:+.3f}]"
        )

print("\nOutput:", output)
print("[PASS] S31AU scoring completed")
