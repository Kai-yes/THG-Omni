#!/usr/bin/env python3

import csv
import json
from pathlib import Path

import numpy as np

from S02_score_nextqa import (
    ROOT, ANSWER_PATH, TYPE_ORDER, GROUPS,
    load_rows, sample_id, normalize_gold,
    normalize_prediction, accuracy,
)

BASE = ROOT / "outputs/nextqa"
OUT = BASE / "s12_accuracy_by_type"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "Qwen2.5-Omni-7B":
        BASE / "s09_model_comparison_v1/backbone/nextqa_backbone_test_8564.json",

    "Task-LoRA (No Graph)":
        BASE / "s09_model_comparison_v1/task_lora_no_graph/nextqa_task_lora_no_graph_test_8564.json",

    "Graph-SFT (No Graph)":
        BASE / "s09_model_comparison_v1/graph_sft_no_graph/nextqa_graph_sft_no_graph_test_8564.json",

    "Graph-SFT (Matched Graph)":
        BASE / "s09_model_comparison_v1/graph_sft_matched_graph/nextqa_graph_sft_matched_graph_test_8564.json",

    "THG-Omni (No Graph)":
        BASE / "s07_paired_graph_inference_v3/thg_no_graph/nextqa_thg_no_graph_test_8564.json",

    "THG-Omni (Matched Graph)":
        BASE / "s07_paired_graph_inference_v3/thg_matched_graph/nextqa_thg_matched_graph_test_8564.json",
}


def make_map(rows, name):
    result = {}
    for row in rows:
        sid = sample_id(row)
        if sid in result:
            raise RuntimeError(f"Duplicate ID in {name}: {sid}")
        result[sid] = row
    return result


answers = load_rows(ANSWER_PATH)

if len(answers) != 8564:
    raise RuntimeError("Answer count must be 8564")

gold_map = make_map(answers, "answers")
ids = [sample_id(row) for row in answers]

gold = np.array([
    normalize_gold(gold_map[sid])
    for sid in ids
])

predictions = {}
types = None

for model, path in FILES.items():
    rows = load_rows(path)

    if len(rows) != 8564:
        raise RuntimeError(f"{model}: expected 8564 predictions")

    row_map = make_map(rows, model)

    if set(row_map) != set(gold_map):
        raise RuntimeError(f"{model}: sample IDs do not match")

    current_types = np.array([
        str(row_map[sid].get("question_type") or "")
        for sid in ids
    ])

    if not np.isin(current_types, TYPE_ORDER).all():
        raise RuntimeError(f"{model}: invalid question type")

    if types is None:
        types = current_types
    elif not np.array_equal(types, current_types):
        raise RuntimeError(f"{model}: question types differ")

    predictions[model] = np.array([
        normalize_prediction(row_map[sid].get("prediction"))
        for sid in ids
    ])

print("TOTAL QUESTIONS:", len(ids))
print("ANSWER FILE:", ANSWER_PATH)

print("\n========== QUESTION COUNTS ==========")

for name, members in GROUPS.items():
    count = int(np.isin(types, list(members)).sum())
    print(f"{name:15s}: {count}")

for t in TYPE_ORDER:
    print(f"{t:15s}: {int((types == t).sum())}")

summary = []
detailed = []

for model, pred in predictions.items():
    correct = pred == gold

    record = {"Model": model}

    for name, members in GROUPS.items():
        mask = np.isin(types, list(members))
        record[name] = accuracy(correct, mask)

        detailed.append({
            "Model": model,
            "Category": name,
            "Correct": int(correct[mask].sum()),
            "Total": int(mask.sum()),
            "Accuracy": accuracy(correct, mask),
        })

    record["Overall"] = accuracy(correct)
    summary.append(record)

    detailed.append({
        "Model": model,
        "Category": "Overall",
        "Correct": int(correct.sum()),
        "Total": len(ids),
        "Accuracy": accuracy(correct),
    })

    for t in TYPE_ORDER:
        mask = types == t
        detailed.append({
            "Model": model,
            "Category": t,
            "Correct": int(correct[mask].sum()),
            "Total": int(mask.sum()),
            "Accuracy": accuracy(correct, mask),
        })


print("\n========== MAIN ACCURACY TABLE ==========")

print(
    f'{"Model":35s} '
    f'{"Causal":>10s} '
    f'{"Temporal":>10s} '
    f'{"Descriptive":>13s} '
    f'{"Overall":>10s}'
)

for row in summary:
    print(
        f'{row["Model"]:35s} '
        f'{row["Causal"]:10.2f} '
        f'{row["Temporal"]:10.2f} '
        f'{row["Descriptive"]:13.2f} '
        f'{row["Overall"]:10.2f}'
    )


print("\n========== FINE-GRAINED ACCURACY ==========")

for t in TYPE_ORDER:
    print(f"\n[{t}]")
    for model, pred in predictions.items():
        mask = types == t
        correct = pred == gold
        print(
            f"{model:35s} "
            f"{int(correct[mask].sum()):5d}/"
            f"{int(mask.sum()):5d} "
            f"{accuracy(correct, mask):7.2f}%"
        )


print("\n========== GRAPH BENEFIT / HARM ==========")

pairs = [
    ("Graph-SFT (No Graph)", "Graph-SFT (Matched Graph)"),
    ("THG-Omni (No Graph)", "THG-Omni (Matched Graph)"),
]

for a_name, b_name in pairs:
    a = predictions[a_name] == gold
    b = predictions[b_name] == gold

    print(f"\n{a_name} -> {b_name}")

    masks = {"Overall": np.ones(len(ids), dtype=bool)}

    for name, members in GROUPS.items():
        masks[name] = np.isin(types, list(members))

    for name, mask in masks.items():
        benefit = int(((~a) & b & mask).sum())
        harm = int((a & (~b) & mask).sum())

        improvement = accuracy(b, mask) - accuracy(a, mask)

        print(
            f"{name:15s} "
            f"corrected={benefit:4d} "
            f"harmed={harm:4d} "
            f"net={benefit-harm:+4d} "
            f"delta={improvement:+.2f} pp"
        )


with (OUT / "accuracy_summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Model", "Causal", "Temporal",
            "Descriptive", "Overall"
        ],
    )
    writer.writeheader()
    writer.writerows(summary)


with (OUT / "accuracy_detailed.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Model", "Category", "Correct",
            "Total", "Accuracy"
        ],
    )
    writer.writeheader()
    writer.writerows(detailed)


latex = [
    r"\begin{tabular}{lcccc}",
    r"\toprule",
    r"Model & Causal & Temporal & Descriptive & Overall \\",
    r"\midrule",
]

for row in summary:
    name = row["Model"].replace("_", r"\_")

    latex.append(
        f'{name} & '
        f'{row["Causal"]:.2f} & '
        f'{row["Temporal"]:.2f} & '
        f'{row["Descriptive"]:.2f} & '
        f'{row["Overall"]:.2f} '
        + r"\\"
    )

latex += [
    r"\bottomrule",
    r"\end{tabular}",
]

(OUT / "accuracy_table.tex").write_text(
    "\n".join(latex) + "\n",
    encoding="utf-8",
)

print("\nOUTPUT DIRECTORY:", OUT)
print("FINAL_AUDIT: PASS")
