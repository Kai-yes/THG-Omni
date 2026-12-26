#!/usr/bin/env python3
"""Model-based evidence judge for frozen S23E semantic claims."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse, gc, hashlib, json, re
from collections import Counter
from pathlib import Path

import av
import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

ROOT = _thg.ROOT
MODEL = _thg.OMNI
S23B = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
S23E = ROOT / "outputs/training/s23e_frozen_semantic_annotations_v1"
OUTPUT = ROOT / "outputs/training/s23f_semantic_evidence_judge_v1"
VALID_SPLITS = {"train", "development", "final_test"}
VERDICTS = {"supported", "unsupported", "uncertain"}
VIDEO_FPS, VIDEO_MIN_PIXELS, VIDEO_MAX_PIXELS = 0.5, 28 * 28, 196 * 196
IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS = 256 * 256, 1024 * 1024

SYSTEM_PROMPT = """You are a conservative multimodal evidence judge. Rewatch the complete video,
listen to available audio, and inspect the labelled contact sheet. Judge each claim independently.
Use supported only for direct visual or audible support, unsupported for contradiction, and uncertain
for insufficient or ambiguous evidence. Proximity alone does not prove interaction or intent. For an
intent claim, supported means a conservative interpretation well grounded in observable behavior.
Do not answer benchmark questions. Return one JSON object only."""


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def claim_id(job_id, kind, index):
    raw = f"S23F_V1|{job_id}|{kind}|{index}".encode()
    return "clm_" + hashlib.sha256(raw).hexdigest()[:18]


def flatten_claims(row):
    ann, job_id, claims, counts = row["annotation"], row["annotation_job_id"], [], Counter()

    def add(kind, content):
        idx = counts[kind]
        counts[kind] += 1
        claims.append({"claim_id": claim_id(job_id, kind, idx), "claim_type": kind, "content": content})

    for person in ann.get("people", []):
        if not isinstance(person, dict):
            continue
        node = person.get("node_id")
        for value in person.get("visible_attributes", []):
            if isinstance(value, str) and value.strip():
                add("visible_attribute", {"node_id": node, "attribute": value.strip()})
        for segment in person.get("emotion_segments", []):
            if isinstance(segment, dict):
                add("emotion_segment", {"node_id": node, **segment})
        for segment in person.get("action_segments", []):
            if isinstance(segment, dict):
                add("action_segment", {"node_id": node, **segment})
    for value in ann.get("interactions", []):
        if isinstance(value, dict):
            add("interaction", value)
    for value in ann.get("intent_hypotheses", []):
        if isinstance(value, dict):
            add("intent_hypothesis", value)
    return claims


def extract_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text or "").strip(), flags=re.I)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    start, depth, quoted, escaped = text.find("{"), 0, False, False
    if start < 0:
        return None
    for i in range(start, len(text)):
        c = text[i]
        if quoted:
            if escaped: escaped = False
            elif c == "\\": escaped = True
            elif c == '"': quoted = False
        else:
            if c == '"': quoted = True
            elif c == "{": depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:i + 1])
                        return value if isinstance(value, dict) else None
                    except Exception:
                        return None
    return None


def normalize(value):
    if not isinstance(value, dict): return value, []
    value, actions = dict(value), []
    items = value.get("claims")
    if isinstance(items, dict):
        converted = []
        for cid, item in items.items():
            if isinstance(item, str): converted.append({"claim_id": cid, "verdict": item, "reason": ""})
            elif isinstance(item, dict):
                item = dict(item); item.setdefault("claim_id", cid); converted.append(item)
        value["claims"] = converted
        actions.append("claim_mapping_to_list")
    return value, actions


def validate(value, expected):
    if not isinstance(value, dict) or not isinstance(value.get("claims"), list): return ["claims_not_list"]
    errors, seen = [], set()
    for i, item in enumerate(value["claims"]):
        if not isinstance(item, dict): errors.append(f"claim_{i}_not_object"); continue
        cid = str(item.get("claim_id", ""))
        if cid not in expected: errors.append(f"claim_{i}_unknown_id")
        if cid in seen: errors.append(f"claim_{i}_duplicate_id")
        seen.add(cid)
        if str(item.get("verdict", "")).strip().lower() not in VERDICTS:
            errors.append(f"claim_{i}_invalid_verdict")
    if seen != expected: errors.append("claim_id_set_mismatch")
    return sorted(set(errors))


def video_has_audio(path):
    try:
        container = av.open(str(path))
        try: return any(stream.type == "audio" for stream in container.streams)
        finally: container.close()
    except Exception: return False


def messages(job, claims):
    video, sheet = Path(job["video_path"]), Path(job["contact_sheet_path"])
    audio = video_has_audio(video)
    content = [{"type": "video", "video": str(video), "fps": VIDEO_FPS,
                "min_pixels": VIDEO_MIN_PIXELS, "max_pixels": VIDEO_MAX_PIXELS}]
    if audio: content.append({"type": "audio", "audio": str(video)})
    content += [
        {"type": "image", "image": str(sheet), "min_pixels": IMAGE_MIN_PIXELS, "max_pixels": IMAGE_MAX_PIXELS},
        {"type": "text", "text": "Evaluate every claim. Preserve every claim_id. Return "
         "{\"claims\":[{\"claim_id\":...,\"verdict\":\"supported|unsupported|uncertain\","
         "\"reason\":\"brief observable reason\"}]}. Claims:\n" +
         json.dumps(claims, ensure_ascii=False, separators=(",", ":"))},
    ]
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content}], audio


def main(args):
    ann_path = args.s23e_root / f"{args.split}_format_valid.jsonl"
    freeze = load_json(args.s23e_root / "s23e_freeze_manifest.json")
    expected_hash = freeze["splits"][args.split]["format_valid_sha256"]
    if sha256(ann_path) != expected_hash: raise RuntimeError("S23E frozen annotation hash mismatch")
    package_rows = load_jsonl(args.s23b_root / f"s23b_{args.split}_annotation_manifest.jsonl")
    packages = {x["annotation_job_id"]: x for x in package_rows}
    prepared = []
    for row in load_jsonl(ann_path):
        claims = flatten_claims(row)
        if claims: prepared.append((row, packages[row["annotation_job_id"]], claims))
    if args.max_videos is not None: prepared = prepared[:args.max_videos]
    suffix = f"_{args.max_videos}" if args.max_videos is not None else ""
    output = args.output_root / f"{args.split}{suffix}.json"
    results = load_json(output) if output.exists() else []
    expected_ids = {x[0]["annotation_job_id"] for x in prepared}
    finished = {x["annotation_job_id"] for x in results}
    if len(finished) != len(results) or not finished <= expected_ids: raise RuntimeError("Bad resume output IDs")

    print("=" * 108); print("S23F — MULTIMODAL SEMANTIC EVIDENCE JUDGE")
    print("Split:", args.split); print("Videos with claims:", len(prepared)); print("Resume results:", len(results))
    print("S23E hash verified: YES"); print("Benchmark GT / questions / predictions used: NO")
    processor = Qwen2_5OmniProcessor.from_pretrained(str(args.model_path), local_files_only=True)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(args.model_path), torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa", local_files_only=True)
    model.eval()

    for index, (ann_row, job, claims) in enumerate(prepared, 1):
        jid = ann_row["annotation_job_id"]
        if jid in finished: continue
        try:
            msg, audio = messages(job, claims)
            audios, images, videos = process_mm_info(msg, use_audio_in_video=False)
            prompt = processor.apply_chat_template([msg], tokenize=False, add_generation_prompt=True)
            inputs = processor(text=prompt, audio=audios, images=images, videos=videos,
                               return_tensors="pt", padding=True, use_audio_in_video=False)
            inputs = inputs.to(model.device).to(model.dtype)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            raw = processor.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            parsed, actions = normalize(extract_json(raw))
            ids = {x["claim_id"] for x in claims}
            errors = validate(parsed, ids) if parsed else ["unparsed_json"]
            counts = Counter()
            if not errors:
                for item in parsed["claims"]:
                    item["verdict"] = str(item["verdict"]).strip().lower(); counts[item["verdict"]] += 1
            results.append({"annotation_job_id": jid, "split": args.split, "claim_count": len(claims),
                            "judgments": parsed, "json_parsed": parsed is not None, "schema_valid": not errors,
                            "validation_errors": errors, "normalization_actions": actions,
                            "verdict_counts": dict(counts), "raw_output": raw, "has_audio": audio,
                            "protocol": {"model_path": str(args.model_path), "adapter_used": False,
                                         "max_new_tokens": args.max_new_tokens, "do_sample": False,
                                         "benchmark_ground_truth_available": False}})
            finished.add(jid); atomic_json(output, results)
            print(f"[{index:04d}/{len(prepared):04d}] {jid} | claims={len(claims)} | schema={'YES' if not errors else 'NO'}")
            del msg, audios, images, videos, inputs, generated; gc.collect(); torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as exc:
            gc.collect(); torch.cuda.empty_cache()
            raise RuntimeError(f"CUDA OOM at {jid}; rerun to resume") from exc

    if finished != expected_ids: raise RuntimeError("Final judge IDs mismatch")
    valid = [x for x in results if x["schema_valid"]]
    verdicts = Counter()
    for row in valid: verdicts.update(row["verdict_counts"])
    atomic_json(output.with_name(output.stem + "_summary.json"), {
        "status": "PASS", "split": args.split, "videos": len(results), "schema_valid_videos": len(valid),
        "schema_invalid_videos": len(results)-len(valid), "verdict_counts": dict(verdicts),
        "annotation_sha256": sha256(ann_path), "judge_output_sha256": sha256(output),
        "benchmark_ground_truth_used": False, "judge_is_model_based_not_human_ground_truth": True})
    print("=" * 108); print("S23F JUDGE FINISHED"); print("Split:", args.split)
    print("Videos:", len(results)); print("Schema valid:", len(valid)); print("Verdicts:", dict(verdicts))
    print("Output:", output.resolve()); print("Benchmark GT used: NO")
    print("[PASS] Model-based judgments saved; they are not human ground truth.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=sorted(VALID_SPLITS))
    p.add_argument("--s23b_root", type=Path, default=S23B); p.add_argument("--s23e_root", type=Path, default=S23E)
    p.add_argument("--output_root", type=Path, default=OUTPUT); p.add_argument("--model_path", type=Path, default=MODEL)
    p.add_argument("--max_videos", type=int); p.add_argument("--max_new_tokens", type=int, default=1536)
    return p.parse_args()


if __name__ == "__main__": main(parse_args())
