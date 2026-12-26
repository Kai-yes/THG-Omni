#!/usr/bin/env python3
"""Build the frozen fine-grained Graph-SFT train/development dataset.

Combines stratified deterministic S23A graph QA with HumanOmniV2-supported
semantic claims from S23G. Semantic A/B positions are counterbalanced for every
augmentation variant. Test data is never loaded. Benchmark QA/GT is never read.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

import S23F_run_semantic_evidence_judge as s23f
import S23F3_calibrate_humanomniv2_evidence_judge as s23f3

ROOT = _thg.ROOT
S23A = ROOT / "outputs/training/s23a_deterministic_graph_qa_v1"
S23B = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
S23G = ROOT / "outputs/training/s23g_humanomni_verified_claims_v1"
OUTPUT = ROOT / "outputs/training/s24_verified_graph_sft_dataset_v1"
DET_TRAIN_CAP = 250
DET_DEV_CAP = 100
SEMANTIC_TRAIN_PER_TYPE = 200
TYPES = ("visible_attribute", "emotion_segment", "action_segment", "interaction", "intent_hypothesis")
QUESTION_TEMPLATES = (
    "Which statement is best supported by the video and its structured scene evidence?",
    "Based on the multimodal evidence and person-centric graph, which description is supported?",
    "Select the claim that is consistent with the observed video and structured evidence.",
)

def sha(path): return s23f.sha256(path)
def stable(*parts): return hashlib.sha256("|".join(map(str,parts)).encode()).hexdigest()
def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=Path(str(path)+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); tmp.replace(path)
def write_jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=Path(str(path)+".tmp")
    tmp.write_text("".join(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n" for x in rows),encoding="utf-8"); tmp.replace(path)

def load_packages(root,split):
    rows=s23f.load_jsonl(root/f"s23b_{split}_annotation_manifest.jsonl")
    return {x["annotation_job_id"]:x for x in rows}, {x["video_key"]:x for x in rows}

def graph_contexts(rows):
    grouped=defaultdict(list)
    for row in rows: grouped[row["video_key"]].append(row)
    result={}
    for key,values in grouped.items():
        values.sort(key=lambda x:(len(x["graph_context"]),x["qa_id"]))
        result[key]=(values[0]["graph_context"],values[0]["qa_id"])
    return result

def deterministic_subset(rows,cap,split,video_packages):
    grouped=defaultdict(list)
    for row in rows: grouped[row["task_type"]].append(row)
    selected=[]
    for kind,values in sorted(grouped.items()):
        values.sort(key=lambda x:stable("S24DET",split,x["qa_id"]))
        for row in values[:cap]:
            out=dict(row); pkg=video_packages.get(row["video_key"])
            out.update({"sample_kind":"deterministic_graph_qa","semantic_claim_type":None,
                        "video_path":pkg.get("video_path") if pkg else None,
                        "s24_selection_key":stable("S24DET",split,row["qa_id"])})
            selected.append(out)
    return selected

def supported_claims(s23g,split):
    selected={x["source_claim_id"]:x for x in s23f.load_jsonl(s23g/f"{split}_selected_claims.jsonl")}
    judgments=json.loads((s23g/f"{split}_humanomni_judgments.json").read_text(encoding="utf-8"))
    valid=[x for x in judgments if x.get("schema_valid") and x.get("decision")=="original_supported"]
    ids=[x["source_claim_id"] for x in valid]
    if len(ids)!=len(set(ids)): raise RuntimeError(f"Duplicate HumanOmni judgments: {split}")
    missing=set(ids)-set(selected)
    if missing: raise RuntimeError(f"Judgment IDs missing from selection: {split}")
    return [selected[cid] for cid in ids], judgments

def semantic_row(item,variant,split,packages,contexts):
    pkg=packages[item["annotation_job_id"]]; video_key=pkg["video_key"]
    if video_key not in contexts: raise RuntimeError(f"No deterministic graph context for {video_key}")
    claim=item["claim"]; positive=s23f3.positive_statement(claim); negative=s23f3.negative_statement(positive)
    original_a=int(stable("S24SEM",item["source_claim_id"],variant),16)%2==0
    choices=[f"A. {positive if original_a else negative}",f"B. {negative if original_a else positive}",
             "C. The available multimodal evidence is insufficient to decide between A and B."]
    context,context_qa=contexts[video_key]
    qid="s24sem_"+stable("S24SEMID",split,item["source_claim_id"],variant)[:20]
    source_ids=pkg.get("source_sample_ids") or []
    source_sample_id=source_ids[0] if isinstance(source_ids,list) and source_ids else (source_ids if isinstance(source_ids,str) else None)
    return {"qa_id":qid,"split":split,"sample_kind":"humanomni_verified_semantic_qa",
        "task_type":"semantic_"+item["claim_type"],"semantic_claim_type":item["claim_type"],
        "question":QUESTION_TEMPLATES[variant%len(QUESTION_TEMPLATES)],"choices":choices,
        "target":{"answer":"A" if original_a else "B","evidence":{"source_claim_id":item["source_claim_id"],"humanomni_decision":"original_supported"}},
        "graph_context":context,"graph_context_source_qa_id":context_qa,
        "video_key":video_key,"video_path":pkg["video_path"],"source_sample_id":source_sample_id,
        "source_dataset":pkg.get("source_group"),"label_provenance":"qwen_pseudo_annotation_verified_by_humanomniv2",
        "augmentation_variant":variant,"semantic_pseudo_annotation_not_appended_to_graph_context":True,
        "s24_selection_key":stable("S24SEM",item["source_claim_id"],variant)}

def semantic_train(items,packages,contexts):
    grouped=defaultdict(list)
    for x in items: grouped[x["claim_type"]].append(x)
    result=[]
    for kind in TYPES:
        values=sorted(grouped[kind],key=lambda x:stable("S24SEMBASE",x["source_claim_id"]))
        if not values: raise RuntimeError(f"No supported train claim for {kind}")
        for index in range(SEMANTIC_TRAIN_PER_TYPE):
            base=values[index%len(values)]; variant=index//len(values)
            result.append(semantic_row(base,variant,"train",packages,contexts))
    return result

def semantic_dev(items,packages,contexts):
    return [semantic_row(x,0,"development",packages,contexts) for x in sorted(items,key=lambda x:stable("S24DEVSEM",x["source_claim_id"]))]

def main(args):
    freeze=json.loads((args.s23g/"s23g_selection_freeze_manifest.json").read_text(encoding="utf-8"))
    products={}; source_hashes={}
    for split,cap in (("train",DET_TRAIN_CAP),("development",DET_DEV_CAP)):
        det_path=args.s23a/f"s23a_{split}.jsonl"; det_rows=s23f.load_jsonl(det_path)
        packages,video_packages=load_packages(args.s23b,split); contexts=graph_contexts(det_rows)
        selected_path=args.s23g/f"{split}_selected_claims.jsonl"
        if sha(selected_path)!=freeze["splits"][split]["selected_sha256"]: raise RuntimeError(f"S23G selection hash mismatch: {split}")
        supported,judgments=supported_claims(args.s23g,split)
        deterministic=deterministic_subset(det_rows,cap,split,video_packages)
        semantic=semantic_train(supported,packages,contexts) if split=="train" else semantic_dev(supported,packages,contexts)
        combined=deterministic+semantic; combined.sort(key=lambda x:stable("S24ORDER",split,x["qa_id"]))
        out=args.output/f"s24_{split}.jsonl"; write_jsonl(out,combined)
        products[split]={"rows":len(combined),"deterministic_rows":len(deterministic),"semantic_rows":len(semantic),
            "unique_supported_semantic_claims":len(supported),"task_counts":dict(Counter(x["task_type"] for x in combined)),
            "video_count":len({x["video_key"] for x in combined}),"sha256":sha(out)}
        source_hashes[split]={"s23a":sha(det_path),"s23g_selected":sha(selected_path),
            "s23g_judgments":sha(args.s23g/f"{split}_humanomni_judgments.json")}
    train_videos={x["video_key"] for x in s23f.load_jsonl(args.output/"s24_train.jsonl")}
    dev_videos={x["video_key"] for x in s23f.load_jsonl(args.output/"s24_development.jsonl")}
    overlap=len(train_videos&dev_videos)
    if overlap: raise RuntimeError("Train/development video leakage")
    protocol={"schema_version":"s24_v1","products":products,"source_hashes":source_hashes,
        "deterministic_train_cap_per_task":DET_TRAIN_CAP,"deterministic_dev_cap_per_task":DET_DEV_CAP,
        "semantic_train_target_per_type":SEMANTIC_TRAIN_PER_TYPE,"recommended_training_epochs":3,
        "train_development_video_overlap":overlap,"final_test_loaded":False,"benchmark_ground_truth_used":False,
        "semantic_pseudo_annotations_appended_to_graph_context":False,"humanomni_is_model_based_judge_not_human_ground_truth":True}
    atomic_json(args.output/"s24_protocol_and_freeze.json",protocol)
    print("="*108); print("S24 VERIFIED GRAPH-SFT DATASET FINISHED")
    for split,info in products.items(): print(split,info)
    print("Train/development video overlap: 0"); print("Final test loaded: NO")
    print("Benchmark GT / questions / answers / options / solutions / predictions used: NO")
    print("FINAL_AUDIT: PASS")

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--s23a",type=Path,default=S23A); p.add_argument("--s23b",type=Path,default=S23B)
    p.add_argument("--s23g",type=Path,default=S23G); p.add_argument("--output",type=Path,default=OUTPUT); return p.parse_args()
if __name__=="__main__": main(parse_args())
