#!/usr/bin/env python3
"""Freeze a balanced semantic-claim subset and verify it with HumanOmniV2.

Stages:
  prepare: CPU-only deterministic selection and immutable manifest creation.
  judge:   single-claim HumanOmniV2 inference for one split with resume support.

No benchmark question, option, answer, solution, or prior prediction is read.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse, gc, hashlib, json
from collections import Counter
from pathlib import Path

import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

import S23F_run_semantic_evidence_judge as s23f
import S23F3_calibrate_humanomniv2_evidence_judge as s23f3
import S23F4_calibrate_humanomniv2_paired_choice as s23f4
import S23F5_calibrate_humanomniv2_single_choice as s23f5

ROOT = _thg.ROOT
MODEL = _thg.HUMAN
S23B = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
S23E = ROOT / "outputs/training/s23e_frozen_semantic_annotations_v1"
CALIBRATION = ROOT / "outputs/training/s23f5_humanomniv2_single_choice_calibration_v1/development_single_choice_calibration.json"
OUTPUT = ROOT / "outputs/training/s23g_humanomni_verified_claims_v1"
TYPES = ("visible_attribute", "emotion_segment", "action_segment", "interaction", "intent_hypothesis")
# Per-type quotas stay below the number of videos so the frozen subset can
# enforce one claim per video and maximize visual diversity.
QUOTAS = {"train": 110, "development": 12, "final_test": 40}

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in rows), encoding="utf-8")
    tmp.replace(path)

def stable_key(split, claim_id):
    return hashlib.sha256(f"S23G_V1|{split}|{claim_id}".encode()).hexdigest()

def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version":"s23g_v1", "quotas_per_type":QUOTAS,
                "claim_types":list(TYPES), "benchmark_ground_truth_used":False, "splits":{}}
    all_video_sets = {}
    for split in ("train", "development", "final_test"):
        ann_path = args.s23e / f"{split}_format_valid.jsonl"
        freeze = json.loads((args.s23e / "s23e_freeze_manifest.json").read_text(encoding="utf-8"))
        if s23f.sha256(ann_path) != freeze["splits"][split]["format_valid_sha256"]:
            raise RuntimeError(f"S23E hash mismatch: {split}")
        candidates = {kind:[] for kind in TYPES}
        for row in s23f.load_jsonl(ann_path):
            jid = row["annotation_job_id"]
            for claim in s23f.flatten_claims(row):
                kind = claim["claim_type"]
                if kind in candidates:
                    candidates[kind].append({"split":split, "annotation_job_id":jid,
                        "source_claim_id":claim["claim_id"], "claim_type":kind,
                        "claim":claim, "selection_key":stable_key(split, claim["claim_id"])})
        for kind in TYPES:
            candidates[kind].sort(key=lambda x:x["selection_key"])
        selected, used_videos = [], set()
        for kind in TYPES:
            for item in candidates[kind]:
                if item["annotation_job_id"] in used_videos: continue
                selected.append(item); used_videos.add(item["annotation_job_id"])
                if sum(x["claim_type"] == kind for x in selected) == QUOTAS[split]: break
        counts = Counter(x["claim_type"] for x in selected)
        if any(counts[kind] != QUOTAS[split] for kind in TYPES):
            raise RuntimeError(f"Could not satisfy balanced one-claim-per-video quota for {split}: {dict(counts)}")
        selected.sort(key=lambda x:(x["claim_type"], x["selection_key"]))
        out = args.output / f"{split}_selected_claims.jsonl"
        write_jsonl(out, selected)
        all_video_sets[split] = used_videos
        manifest["splits"][split] = {"claims":len(selected), "videos":len(used_videos),
            "type_counts":dict(counts), "source_s23e_sha256":s23f.sha256(ann_path),
            "selected_sha256":s23f.sha256(out)}
    manifest["train_development_video_overlap"] = len(all_video_sets["train"] & all_video_sets["development"])
    manifest["training_final_test_video_overlap"] = len((all_video_sets["train"] | all_video_sets["development"]) & all_video_sets["final_test"])
    if manifest["train_development_video_overlap"] or manifest["training_final_test_video_overlap"]:
        raise RuntimeError("Video split leakage detected")
    atomic_json(args.output / "s23g_selection_freeze_manifest.json", manifest)
    print("="*108); print("S23G SELECTION FREEZE FINISHED")
    for split, info in manifest["splits"].items(): print(split, info)
    print("Train/dev overlap: 0"); print("Training/test overlap: 0")
    print("Benchmark GT / questions / answers / options / solutions / predictions used: NO")
    print("FINAL_AUDIT: PASS")

def make_unit(row, package):
    claim = row["claim"]; positive = s23f3.positive_statement(claim); negative = s23f3.negative_statement(positive)
    isa = s23f4.original_is_a(claim["claim_id"])
    return {"unit_id":row["source_claim_id"], "annotation_job_id":row["annotation_job_id"],
        "source_claim_id":row["source_claim_id"], "claim_type":row["claim_type"],
        "original_option":"A" if isa else "B", "negated_option":"B" if isa else "A",
        "A":positive if isa else negative, "B":negative if isa else positive, "package":package}

def judge(args):
    freeze_path = args.output / "s23g_selection_freeze_manifest.json"
    if not freeze_path.is_file(): raise RuntimeError("Run --stage prepare first")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    selected_path = args.output / f"{args.split}_selected_claims.jsonl"
    if s23f.sha256(selected_path) != freeze["splits"][args.split]["selected_sha256"]:
        raise RuntimeError("Frozen selected-claim hash mismatch")
    packages = {x["annotation_job_id"]:x for x in s23f.load_jsonl(args.s23b / f"s23b_{args.split}_annotation_manifest.jsonl")}
    units = [make_unit(row, packages[row["annotation_job_id"]]) for row in s23f.load_jsonl(selected_path)]
    if args.max_claims is not None: units = units[:args.max_claims]
    output = args.output / f"{args.split}_humanomni_judgments.json"
    results = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    unit_map = {x["unit_id"]:x for x in units}
    for saved in results:
        if saved.get("unit_id") in unit_map: s23f5.reparse(saved, unit_map[saved["unit_id"]])
    # Reuse exact S23F5 development decisions when the same selected claim was calibrated.
    if args.split == "development" and args.calibration.is_file():
        existing = {x.get("unit_id") for x in results}
        by_claim = {x.get("source_claim_id"):x for x in json.loads(args.calibration.read_text(encoding="utf-8")) if x.get("schema_valid")}
        for unit in units:
            cached = by_claim.get(unit["source_claim_id"])
            if cached and unit["unit_id"] not in existing:
                saved = dict(cached); saved["unit_id"] = unit["unit_id"]
                saved["provenance"] = "s23f5_calibration_reuse"; s23f5.reparse(saved, unit)
                results.append(saved); existing.add(unit["unit_id"])
    atomic_json(output, results)
    finished = {x.get("unit_id") for x in results if x.get("schema_valid")}
    print("="*108); print("S23G HUMANOMNI JUDGE"); print("Split:",args.split)
    print("Selected claims:",len(units)); print("Valid resume/reused:",len(finished))
    print("Benchmark GT / questions / answers / options / solutions / predictions used: NO")
    processor=model=None
    if len(finished)<len(units):
        processor=Qwen2_5OmniProcessor.from_pretrained(str(args.model),local_files_only=True)
        model=Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(str(args.model),torch_dtype=torch.bfloat16,attn_implementation=args.attention,local_files_only=True)
        model.to(torch.device("cuda:0")); model.eval()
    for i,unit in enumerate(units,1):
        if unit["unit_id"] in finished: continue
        msg,audio=s23f5.build_messages(unit)
        audios,images,videos=process_mm_info(msg,use_audio_in_video=False)
        prompt=processor.apply_chat_template([msg],tokenize=False,add_generation_prompt=True)
        inputs=processor(text=prompt,audio=audios,images=images,videos=videos,return_tensors="pt",padding=True,use_audio_in_video=False)
        inputs=inputs.to(model.device).to(model.dtype)
        with torch.inference_mode(): generated=model.generate(**inputs,use_audio_in_video=False,max_new_tokens=args.max_new_tokens,do_sample=False)
        raw=processor.decode(generated[0,inputs.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
        saved={"unit_id":unit["unit_id"],"annotation_job_id":unit["annotation_job_id"],"source_claim_id":unit["source_claim_id"],"claim_type":unit["claim_type"],"original_option":unit["original_option"],"raw_output":raw,"has_audio":audio,"provenance":"s23g_inference"}
        s23f5.reparse(saved,unit); results=[x for x in results if x.get("unit_id")!=unit["unit_id"]]; results.append(saved); atomic_json(output,results)
        if saved["schema_valid"]: finished.add(unit["unit_id"])
        print(f"[{i:04d}/{len(units):04d}] {unit['unit_id']} | {saved['decision']} | schema={'YES' if saved['schema_valid'] else 'NO'}")
        del msg,audios,images,videos,inputs,generated; gc.collect(); torch.cuda.empty_cache()
    valid=[x for x in results if x.get("unit_id") in unit_map and x.get("schema_valid")]
    decisions=Counter(x["decision"] for x in valid); types=Counter(x["claim_type"] for x in valid)
    summary={"status":"PASS" if len(valid)==len(units) else "FAIL","split":args.split,"selected":len(units),"schema_valid":len(valid),"decisions":dict(decisions),"valid_type_counts":dict(types),"benchmark_ground_truth_used":False}
    atomic_json(args.output/f"{args.split}_humanomni_judgments_summary.json",summary)
    print("="*108); print("Schema valid:",len(valid),"/",len(units)); print("Decisions:",dict(decisions)); print("FINAL:",summary["status"])

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--stage",required=True,choices=("prepare","judge")); p.add_argument("--split",choices=("train","development","final_test"))
    p.add_argument("--model",type=Path,default=MODEL); p.add_argument("--s23b",type=Path,default=S23B); p.add_argument("--s23e",type=Path,default=S23E); p.add_argument("--calibration",type=Path,default=CALIBRATION); p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--max_claims",type=int); p.add_argument("--max_new_tokens",type=int,default=1536); p.add_argument("--attention",choices=("flash_attention_2","sdpa"),default="flash_attention_2")
    a=p.parse_args()
    if a.stage=="judge" and not a.split: p.error("--split is required for judge")
    return a

if __name__=="__main__":
    args=parse_args(); prepare(args) if args.stage=="prepare" else judge(args)
