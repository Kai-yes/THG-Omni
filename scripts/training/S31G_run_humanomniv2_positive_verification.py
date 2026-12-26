#!/usr/bin/env python3
"""S31G: blind HumanOmniV2 verification of S31B positive annotations."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse, gc, hashlib, json, re, subprocess
from collections import Counter
from pathlib import Path

import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

ROOT = _thg.ROOT
ANN = ROOT / "outputs/training/s31b_qwen3vl_positive_annotation_pilot_v1/pilot_66/s31b_qwen3vl_annotations.json"
MANIFEST = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1/s23b_development_annotation_manifest.jsonl"
MODEL = _thg.HUMAN
OUT = ROOT / "outputs/training/s31g_humanomniv2_positive_verification_v1"
FIELDS = ("visible_attributes", "emotion_segments", "action_segments", "interactions", "intent_hypotheses")
VERDICTS = {"supported", "unsupported", "uncertain"}

SYSTEM = """You are an independent multimodal evidence verifier. Use the complete video, its audio when available, and the labelled contact sheet. Judge every statement independently. Return supported only when visible or audible evidence directly supports the complete statement, including the referenced person, time interval, attribute/action/emotion/interaction/intent, and interaction arguments. Return unsupported when evidence contradicts it. Return uncertain when evidence is insufficient or ambiguous. Do not infer identity, emotion, interaction, or intent from proximity alone. Do not answer any benchmark question. Return exactly one JSON object inside <answer> tags."""

def load_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def extract_json(text):
    text = str(text or "").strip()
    tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.I | re.S)
    candidates = list(reversed(tags)) + [text]
    for candidate in candidates:
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate.strip(), flags=re.I)
        try:
            value = json.loads(candidate)
            if isinstance(value, dict): return value
        except Exception: pass
        start = candidate.find("{")
        if start < 0: continue
        depth = 0; quoted = False; escaped = False
        for i in range(start, len(candidate)):
            c = candidate[i]
            if quoted:
                if escaped: escaped = False
                elif c == "\\": escaped = True
                elif c == '"': quoted = False
            elif c == '"': quoted = True
            elif c == "{": depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(candidate[start:i+1])
                        if isinstance(value, dict): return value
                    except Exception: break
    xml_source = tags[-1] if tags else text
    xml_items = re.findall(
        r"<judgments>\s*"
        r"<id>\s*(C\d+)\s*</id>\s*"
        r"<verdict>\s*([^<]+?)\s*</verdict>\s*"
        r"<reason>\s*(.*?)\s*</reason>\s*"
        r"</judgments>",
        xml_source,
        flags=re.I | re.S,
    )

    if xml_items:
        return {
            "judgments": [
                {
                    "id": code.upper(),
                    "verdict": verdict.strip().lower(),
                    "reason": re.sub(
                        r"\s+",
                        " ",
                        reason,
                    ).strip(),
                }
                for code, verdict, reason in xml_items
            ]
        }

    # Deterministic recovery for malformed single-claim JSON.
    # Some generations include unescaped quotation marks inside
    # the reason, or continue with redundant C02, C03, ... entries.
    # Only the complete first C01 judgment is recovered here.
    single = re.search(
        r'\{\s*"id"\s*:\s*"C01"\s*,\s*'
        r'"verdict"\s*:\s*"([^"]+)"\s*,\s*'
        r'"reason"\s*:\s*"(.*?)'
        r'(?="\}\s*(?:,\s*\{\s*"id"\s*:\s*"C\d+"|'
        r'\]\s*\}))',
        xml_source,
        flags=re.I | re.S,
    )
    if single:
        return {
            "judgments": [
                {
                    "id": "C01",
                    "verdict": single.group(1).strip().lower(),
                    "reason": re.sub(
                        r"\s+",
                        " ",
                        single.group(2),
                    ).strip(),
                }
            ]
        }

    # Loose single-claim recovery for explicit C01 verdicts.
    # The verifier sometimes emits an explicit verdict and reason but
    # leaves quotation marks or closing braces malformed. This branch
    # recovers only text already present in the model output.
    loose = re.search(
        r'"id"\s*:\s*"C01".{0,400}?'
        r'"verdict"\s*:\s*'
        r'"(supported|unsupported|uncertain)".{0,800}?'
        r'"reason"\s*:\s*"',
        xml_source,
        flags=re.I | re.S,
    )

    if loose:
        reason_source = xml_source[loose.end():]
        reason_source = re.split(
            r"</answer>|</think>|</context>",
            reason_source,
            maxsplit=1,
            flags=re.I,
        )[0]
        reason_source = re.sub(
            r"<[^>]+>",
            " ",
            reason_source,
        )
        reason_source = re.sub(
            r'[\{\}\[\]"]+',
            " ",
            reason_source,
        )
        reason_words = re.findall(
            r"\S+",
            reason_source,
        )[:12]

        if reason_words:
            return {
                "judgments": [
                    {
                        "id": "C01",
                        "verdict": loose.group(1).lower(),
                        "reason": " ".join(reason_words),
                    }
                ]
            }

    return None

def has_audio(path):
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=20)
        return p.returncode == 0 and bool(p.stdout.strip())
    except Exception:
        return False

def ratio(x):
    try: return max(0.0, min(1.0, float(x)))
    except Exception: return None

def statement(kind, item):
    desc = str(item.get("free_description") or item.get("core_label") or "").strip()
    start, end = ratio(item.get("start_ratio")), ratio(item.get("end_ratio"))
    span = ""
    if start is not None and end is not None: span = f" during normalized time {start:.3f} to {end:.3f}"
    if kind == "visible_attributes": return f"The visible attribute of {item.get('node_id')} is: {desc}{span}."
    if kind == "emotion_segments": return f"The emotion of {item.get('node_id')}{span} is: {desc}."
    if kind == "action_segments": return f"The action of {item.get('node_id')}{span} is: {desc}."
    if kind == "interactions": return f"{item.get('subject_node_id')} interacts with {item.get('object_node_id')}{span} as follows: {desc}."
    return f"The observable intent of {item.get('node_id')}{span} is: {desc}."

def build_units(rows, jobs, chunk_size):
    units = []
    for row in rows:
        jid = str(row["annotation_job_id"]); job = jobs[jid]; claims = []
        for field in FIELDS:
            for index, item in enumerate(row["annotation"].get(field, [])):
                raw_id = f"{jid}|{field}|{index}"
                claims.append({"claim_id": "clm_" + hashlib.sha256(raw_id.encode()).hexdigest()[:20], "claim_type": field[:-1] if field.endswith("s") else field, "source_field": field, "source_index": index, "statement": statement(field, item), "annotation": item})
        for offset in range(0, len(claims), chunk_size):
            chunk = claims[offset:offset+chunk_size]
            uid = f"{jid}:chunk_{offset//chunk_size:03d}"
            units.append({"unit_id": uid, "annotation_job_id": jid, "dataset": row.get("dataset"), "video_key": row.get("video_key"), "video_path": job["video_path"], "contact_sheet_path": job["contact_sheet_path"], "claims": chunk})
    return units

def validate(value, codes):
    errors = []
    if not isinstance(value, dict): return ["root_not_object"], []
    judgments = value.get("judgments")

    if judgments is None:
        code_mapping = {
            str(key).strip().upper(): item
            for key, item in value.items()
            if str(key).strip().upper() in codes
        }
        if set(code_mapping) == set(codes):
            judgments = []
            for code in codes:
                item = code_mapping[code]
                if isinstance(item, dict):
                    judgments.append({
                        "id": code,
                        **item,
                    })
                else:
                    judgments.append({
                        "id": code,
                        "verdict": item,
                        "reason": "",
                    })

    if not isinstance(judgments, list):
        return ["judgments_not_list"], []

    normalized = []
    seen = set()
    for i, item in enumerate(judgments):
        if not isinstance(item, dict): errors.append(f"judgment_{i}_not_object"); continue
        code = str(
            item.get("id", "")
        ).strip().upper()

        verdict = str(
            item.get("verdict", "")
        ).strip().lower()

        if verdict in {
            "partially supported",
            "partially_supported",
            "partial",
            "partially-supported",
        }:
            verdict = "uncertain"

        reason = str(
            item.get("reason", "")
        ).strip()
        if code not in codes: errors.append(f"judgment_{i}_unknown_id")
        if code in seen: errors.append(f"judgment_{i}_duplicate_id")
        if verdict not in VERDICTS: errors.append(f"judgment_{i}_invalid_verdict")
        seen.add(code); normalized.append({"id": code, "verdict": verdict, "reason": reason})
    if seen != set(codes): errors.append("judgment_id_set_mismatch")
    return sorted(set(errors)), normalized

def messages(unit, use_audio, video_fps):
    lines = []
    for i, claim in enumerate(unit["claims"], 1): lines.append(f"C{i:02d}: {claim['statement']}")
    codes = [f"C{i:02d}" for i in range(1, len(lines)+1)]
    skeleton = ",".join(
        f'{{"id":"{code}",'
        '"verdict":"supported|unsupported|uncertain",'
        '"reason":"at most 12 words"}}'
        for code in codes
    )
    request = (
        "Judge every statement independently.\n"
        + "\n".join(lines)
        + "\nReturn exactly one JSON object with every"
        + " requested ID exactly once. Do not combine"
        + " statements. Keep each reason under 12 words.\n"
        + '<answer>{"judgments":['
        + skeleton
        + "]}</answer>"
    )
    content = [{"type":"video", "video":unit["video_path"], "fps":video_fps}, {"type":"image", "image":unit["contact_sheet_path"]}, {"type":"text", "text":request}]
    return [{"role":"system", "content":SYSTEM}, {"role":"user", "content":content}], codes

def main(args):
    cuda_reservation = None
    if not args.prepare_only:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        torch.cuda.set_device(0)
        cuda_reservation = torch.empty(
            (1024, 1024),
            dtype=torch.float32,
            device="cuda",
        )
        torch.cuda.synchronize()
        print(
            "CUDA reservation: PASS | logical_device=0 | "
            f"device={torch.cuda.get_device_name(0)}",
            flush=True,
        )

    rows = json.loads(args.annotations.read_text(encoding="utf-8")); rows = [x for x in rows if x.get("schema_valid")]
    if args.max_videos: rows = rows[:args.max_videos]
    jobs = {str(x["annotation_job_id"]):x for x in load_jsonl(args.manifest)}
    assert all(str(x["annotation_job_id"]) in jobs for x in rows)
    units = build_units(rows, jobs, args.chunk_size)

    if args.retry_invalid_from is not None:
        retry_rows = json.loads(
            args.retry_invalid_from.read_text(
                encoding="utf-8"
            )
        )
        invalid_unit_ids = {
            str(row.get("unit_id"))
            for row in retry_rows
            if not row.get("schema_valid")
        }

        units_by_id = {
            str(unit["unit_id"]): unit
            for unit in units
        }
        fallback_units = []

        for requested_id in sorted(invalid_unit_ids):
            nested = re.fullmatch(
                r"(.+):single_(\d+)",
                requested_id,
            )

            if nested is not None:
                parent_id = nested.group(1)
                claim_index = int(nested.group(2))
                parent = units_by_id.get(parent_id)

                if parent is None:
                    raise ValueError(
                        "nested retry parent not found: "
                        + parent_id
                    )

                if not (
                    0 <= claim_index < len(parent["claims"])
                ):
                    raise ValueError(
                        "nested retry claim index out of range: "
                        + requested_id
                    )

                fallback = dict(parent)
                fallback["unit_id"] = requested_id
                fallback["claims"] = [
                    parent["claims"][claim_index]
                ]
                fallback_units.append(fallback)
                continue

            parent = units_by_id.get(requested_id)
            if parent is None:
                raise ValueError(
                    "retry unit not found: " + requested_id
                )

            for claim_index, claim in enumerate(
                parent["claims"]
            ):
                fallback = dict(parent)
                fallback["unit_id"] = (
                    parent["unit_id"]
                    + f":single_{claim_index:02d}"
                )
                fallback["claims"] = [claim]
                fallback_units.append(fallback)

        units = fallback_units

    run_dir = args.output_root / args.run_name; result_path = run_dir / "s31g_humanomniv2_judgments.json"
    existing = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else []
    by_id = {x["unit_id"]:x for x in existing}
    print("S31G HUMANOMNIV2 POSITIVE VERIFICATION", flush=True); print("="*100, flush=True)
    print("Videos:", len(rows), "Units:", len(units), "Claims:", sum(len(x["claims"]) for x in units), flush=True)
    print("Benchmark questions/options/answers used: NO", flush=True); print("Negative claims constructed: NO", flush=True)
    if args.prepare_only: print("Model loaded: NO\nFINAL_AUDIT: PASS", flush=True); return
    processor = Qwen2_5OmniProcessor.from_pretrained(str(args.model), local_files_only=True)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(str(args.model), torch_dtype="auto", device_map="auto", attn_implementation=args.attention, local_files_only=True).eval()
    for n, unit in enumerate(units, 1):
        if unit["unit_id"] in by_id and by_id[unit["unit_id"]].get("schema_valid"):
            print(f"[{n:03d}/{len(units):03d}] {unit['unit_id']} | RESUME", flush=True); continue
        use_audio = args.use_audio and has_audio(Path(unit["video_path"]))
        conversation, codes = messages(unit, use_audio, args.video_fps)
        print(f"[{n:03d}/{len(units):03d}] {unit['unit_id']} | START | audio={'YES' if use_audio else 'NO'}", flush=True)
        raw = ""; errors = []
        try:
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio)
            prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=prompt, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=use_audio)
            inputs = inputs.to(model.device)
            with torch.inference_mode(): generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, use_audio_in_video=use_audio)
            token_ids = generated[0, inputs.input_ids.shape[1]:]
            raw = processor.decode(token_ids, skip_special_tokens=True)
            value = extract_json(raw); errors, judgments = validate(value, codes)
        except Exception as exc:
            errors = ["runtime_" + type(exc).__name__]; judgments = []
        mapped = []
        for item in judgments:
            idx = int(item["id"][1:]) - 1
            if 0 <= idx < len(unit["claims"]): mapped.append({**item, **unit["claims"][idx]})
        record = {k:unit[k] for k in ("unit_id","annotation_job_id","dataset","video_key")}
        record.update({"schema_version":"s31g_positive_verification_v1", "schema_valid":not errors, "validation_errors":errors, "audio_used":use_audio, "judgments":mapped, "raw_output":raw, "humanomniv2_is_human_ground_truth":False, "benchmark_ground_truth_used":False})
        by_id[unit["unit_id"]] = record; atomic_json(result_path, [by_id[x["unit_id"]] for x in units if x["unit_id"] in by_id])
        print(f"[{n:03d}/{len(units):03d}] {unit['unit_id']} | schema={'YES' if not errors else 'NO'}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
    output = [by_id[x["unit_id"]] for x in units if x["unit_id"] in by_id]
    valid = sum(x.get("schema_valid",False) for x in output); verdicts = Counter(j["verdict"] for x in output if x.get("schema_valid") for j in x.get("judgments",[]))
    summary = {"videos":len(rows), "units":len(units), "schema_valid_units":valid, "claims":sum(len(x["claims"]) for x in units), "verdicts":dict(verdicts), "benchmark_ground_truth_used":False, "humanomniv2_is_human_ground_truth":False}
    atomic_json(run_dir / "s31g_summary.json", summary)
    print("="*100, flush=True); print("Schema valid units:", valid, "/", len(units), flush=True); print("Blind verdicts:", dict(verdicts), flush=True); print("Output:", result_path, flush=True); print("FINAL_AUDIT:", "PASS" if valid == len(units) else "FAIL", flush=True)

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--annotations",type=Path,default=ANN); p.add_argument("--manifest",type=Path,default=MANIFEST); p.add_argument("--model",type=Path,default=MODEL); p.add_argument("--output_root",type=Path,default=OUT); p.add_argument("--run_name",default="development_66"); p.add_argument("--max_videos",type=int); p.add_argument("--chunk_size",type=int,default=8); p.add_argument("--max_new_tokens",type=int,default=1536); p.add_argument("--attention",choices=("sdpa","flash_attention_2","eager"),default="sdpa"); p.add_argument("--video_fps",type=float,default=1.0); p.add_argument("--use_audio",action="store_true"); p.add_argument(
        "--retry_invalid_from",
        type=Path,
    ); p.add_argument(
        "--prepare_only",
        action="store_true",
    ); return p.parse_args()

if __name__ == "__main__": main(parse_args())
