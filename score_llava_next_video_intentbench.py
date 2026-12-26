#!/usr/bin/env python3
"""Score the completed LLaVA-NeXT-Video run with S21's exact per-task definitions."""
import thg_paths as _thg

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--s21", type=Path, default=Path("scripts/intentbench/S21_score_frozen_intentbench.py"))
    p.add_argument("--predictions", type=Path, default=Path("outputs/intentbench/llava_next_video_baseline/llava_next_video_2688.json"))
    p.add_argument("--manifest", type=Path, default=Path("outputs/intentbench/s18_frozen_manifest/intentbench_s18_inference_safe_2689.json"))
    p.add_argument("--qa", type=Path, default=_thg.INTENT / 'videos/qa.json')
    p.add_argument("--output", type=Path, default=Path("outputs/intentbench/llava_next_video_baseline/llava_next_video_metrics.json"))
    a = p.parse_args()
    m = load(a.s21.resolve(), "frozen_s21")
    if m.sha256(a.qa) != m.EXPECTED_QA_HASH:
        raise RuntimeError("QA hash differs from the frozen S21 evaluation")
    pred = json.loads(a.predictions.read_text(encoding="utf-8"))
    manifest = m.resolve_manifest_rows(m.load_json(a.manifest))
    qa = m.load_json(a.qa)
    if isinstance(qa, dict):
        qa = qa.get("questions", qa.get("samples", qa))
    if len(pred) != 2688 or len(qa) != 2689 or len(manifest) != 2689:
        raise RuntimeError("Expected predictions=2688, QA=2689, S18=2689")
    mids = {r.get("sample_id", r.get("id")):r for r in manifest}
    ids = [r["id"] for r in pred]
    if len(set(ids)) != 2688 or any(x not in mids for x in ids):
        raise RuntimeError("Invalid prediction alignment")
    metrics = {"Socialiq":[], "EMER":[], "MDPE":[]}
    emer_exact = []
    invalid = Counter()
    for row in pred:
        sid = row["id"]
        item = mids[sid]
        index = item.get("original_row_index")
        if not isinstance(index,int) or not 0 <= index < 2689:
            raise RuntimeError(f"Invalid QA index at {sid}")
        gt = qa[index]
        dataset = item.get("source", item.get("dataset", gt.get("source")))
        if dataset != gt.get("source") or row["dataset"] != dataset:
            raise RuntimeError(f"Dataset mismatch at {sid}")
        if row.get("condition") != "llava_next_video_video_only":
            raise RuntimeError(f"Condition mismatch at {sid}")
        if dataset == "MDPE":
            target = m.normalize_yes_no(gt["answer"])
            try: value = m.normalize_yes_no(row.get("prediction"))
            except (ValueError, TypeError, RuntimeError): value = None; invalid[dataset] += 1
            metrics[dataset].append(float(value == target))
        else:
            target = m.normalize_letters(gt["answer"])
            try: value = m.normalize_letters(row.get("prediction_set"))
            except (ValueError, TypeError, RuntimeError): value = (); invalid[dataset] += 1
            if dataset == "Socialiq":
                metrics[dataset].append(float(value == target))
            elif dataset == "EMER":
                metrics[dataset].append(m.f1_set(value,target))
                emer_exact.append(float(value == target))
            else:
                raise RuntimeError(f"Unknown dataset {dataset}")
    counts = {name:len(scores) for name,scores in metrics.items()}
    if counts != {"Socialiq":2356,"EMER":133,"MDPE":199}:
        raise RuntimeError(f"Dataset counts mismatch {counts}")
    results = dict(model="LLaVA-NeXT-Video-7B-32K", prediction_sha256=m.sha256(a.predictions),
                   manifest_sha256=m.sha256(a.manifest), qa_sha256=m.sha256(a.qa),
                   counts=counts, invalid_predictions=dict(invalid),
                   social_iq_accuracy_percent=100*sum(metrics["Socialiq"])/2356,
                   emer_sample_f1_percent=100*sum(metrics["EMER"])/133,
                   emer_exact_percent=100*sum(emer_exact)/133,
                   mdpe_accuracy_percent=100*sum(metrics["MDPE"])/199,
                   overall_sample_weighted_percent=100*sum(map(sum,metrics.values()))/2688)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(results,indent=2,ensure_ascii=False))

if __name__ == "__main__": main()
