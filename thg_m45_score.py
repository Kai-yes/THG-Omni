"""Score the saved MiniCPM-o 4.5 IntentBench predictions on CPU. Run in the THG project root."""
import thg_paths as _thg

import json
from collections import Counter
from types import SimpleNamespace
import thg_m45_resume as m

def main():
    d = m.OUT / "intent"
    p = d / "full_predictions.json"
    rows = m.read(p)
    ids = [r["id"] for r in rows]
    m.check(len(rows) == len(set(ids)) == 2688 and ids == m.read(d / "selection.json")["full"], "IntentBench sample mismatch")
    m.check(all(r["condition"] == "minicpmo45_no_graph" and r["sample_id"] == r["id"] for r in rows), "Model or ID mismatch")
    counts = Counter(r["dataset"] for r in rows)
    m.check(counts == m.DATASET_COUNTS, counts)
    missing = Counter(r["dataset"] for r in rows if r["prediction"] is None)
    qa = _thg.INTENT / 'videos/qa.json'
    s = m.import_script(m.ROOT / "scripts/intentbench/S21_score_frozen_intentbench.py", "m45_s21")
    m.check(s.sha256(qa) == s.EXPECTED_QA_HASH, "QA file mismatch")
    result = m.score_intent(rows, SimpleNamespace(qa=qa))
    v = result["accuracy_or_sample_f1_pct"]
    result.update(model=m.NAME, condition=m.CONDITION, dataset="intent", num_samples=len(rows),
                  counts=counts, invalid_predictions=missing, unparsed_counted_wrong=sum(missing.values()),
                  prediction_sha256=s.sha256(p), manifest_sha256=s.sha256(m.S18), qa_sha256=s.sha256(qa),
                  social_iq_accuracy_percent=v["Socialiq"], mdpe_accuracy_percent=v["MDPE"],
                  emer_exact_percent=result["emer_exact_pct"], emer_sample_f1_percent=v["EMER"],
                  overall_sample_weighted_percent=result["overall_pct"])
    # Include the EMER precision and recall for Table III with the same fixed denominator.
    gold = s.load_json(qa)
    manifest = s.resolve_manifest_rows(s.load_json(m.S18))
    idx = {r.get("sample_id", r.get("id")): r["original_row_index"] for r in manifest}
    prec = rec = 0.0
    for r in rows:
        if r["dataset"] != "EMER" or r["prediction"] is None:
            continue
        target = s.normalize_letters(gold[idx[r["id"]]]["answer"])
        pred = s.normalize_letters(r["prediction_set"])
        prec += s.precision_set(pred, target)
        rec += s.recall_set(pred, target)
    result.update(emer_precision_percent=100*prec/133, emer_recall_percent=100*rec/133)
    out = d / "metrics.json"
    if out.exists() and m.read(out) != result:
        out = d / "metrics_m45_rescored.json"
    m.check(not out.exists() or m.read(out) == result, "Existing rescored metrics differ")
    m.save_json(out, result)
    print("IntentBench",len(rows),"题，无法解析按零分计入",sum(missing.values()),dict(missing))
    for name, x in (("Social-IQ accuracy",v["Socialiq"]),("EMER precision",result["emer_precision_percent"]),
                    ("EMER recall",result["emer_recall_percent"]),("EMER sample F1",v["EMER"]),
                    ("EMER exact",result["emer_exact_pct"]),("MDPE accuracy",v["MDPE"]),("Overall",result["overall_pct"])):
        print(f"{name:22s} {x:8.4f}%")
    print("保存",out)

if __name__ == "__main__":
    main()
