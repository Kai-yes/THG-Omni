#!/usr/bin/env python3
"""S23F-v4: paired-choice calibration of HumanOmniV2 evidence verification.

For every frozen S23E claim, HumanOmniV2 sees the original statement, its
logical negation, and an insufficient-evidence option in one question. The
original/negated A/B positions are deterministically counterbalanced. This is
a development-only calibration and never reads benchmark QA or predictions.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

import S23F_run_semantic_evidence_judge as s23f
import S23F3_calibrate_humanomniv2_evidence_judge as s23f3


ROOT = _thg.ROOT
MODEL = _thg.HUMAN
S23B = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
S23E = ROOT / "outputs/training/s23e_frozen_semantic_annotations_v1"
OUTPUT = ROOT / "outputs/training/s23f4_humanomniv2_paired_calibration_v1"
CHUNK_SIZE = 4

SYSTEM_PROMPT = """You are HumanOmniV2 acting as a strict multimodal evidence judge.
Understand the full video, available audio, and labelled contact sheet before answering. For each
item, choose exactly one option: the statement best supported by observable evidence, or C when the
evidence is insufficient. A and B are logical opposites, but their order changes across items.
Proximity alone does not prove interaction or intent. Return only the compact answer requested inside
<answer> and </answer>. Do not answer any benchmark question."""


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def original_is_a(claim_id: str) -> bool:
    digest = hashlib.sha256(("S23F4_ORDER|" + claim_id).encode()).digest()
    return digest[0] % 2 == 0


def build_items(rows, packages, max_videos):
    selected = []
    for row in sorted(rows, key=lambda item: item["annotation_job_id"]):
        claims = s23f.flatten_claims(row)
        if claims:
            selected.append((row, claims))
        if len(selected) >= max_videos:
            break

    units = []
    for row, claims in selected:
        job_id = row["annotation_job_id"]
        for chunk_index in range(0, len(claims), CHUNK_SIZE):
            chunk = claims[chunk_index:chunk_index + CHUNK_SIZE]
            items = []
            for claim in chunk:
                positive = s23f3.positive_statement(claim)
                negative = s23f3.negative_statement(positive)
                is_a = original_is_a(claim["claim_id"])
                items.append({
                    "source_claim_id": claim["claim_id"],
                    "claim_type": claim["claim_type"],
                    "original_option": "A" if is_a else "B",
                    "negated_option": "B" if is_a else "A",
                    "A": positive if is_a else negative,
                    "B": negative if is_a else positive,
                    "C": "The available multimodal evidence is insufficient to decide between A and B.",
                })
            units.append({
                "unit_id": f"{job_id}:paired:{chunk_index // CHUNK_SIZE}",
                "annotation_job_id": job_id,
                "chunk_index": chunk_index // CHUNK_SIZE,
                "items": items,
                "package": packages[job_id],
            })
    return selected, units


def build_messages(unit):
    package = unit["package"]
    video = Path(package["video_path"])
    sheet = Path(package["contact_sheet_path"])
    has_audio = s23f.video_has_audio(video)
    questions = []
    for index, item in enumerate(unit["items"], 1):
        questions.append({
            "id": f"C{index}",
            "A": item["A"],
            "B": item["B"],
            "C": item["C"],
        })
    content = [{
        "type": "video", "video": str(video), "fps": s23f.VIDEO_FPS,
        "min_pixels": s23f.VIDEO_MIN_PIXELS, "max_pixels": s23f.VIDEO_MAX_PIXELS,
    }]
    if has_audio:
        content.append({"type": "audio", "audio": str(video)})
    content.extend([
        {"type": "image", "image": str(sheet),
         "min_pixels": s23f.IMAGE_MIN_PIXELS, "max_pixels": s23f.IMAGE_MAX_PIXELS},
        {"type": "text", "text": (
            "Answer every item independently. Output exactly one A, B, or C per ID. "
            "Return only <answer>C1=A;C2=B</answer>, extended through the final ID.\n"
            "Items:\n" + json.dumps(questions, ensure_ascii=False, separators=(",", ":"))
        )},
    ])
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]
    return messages, has_audio


def parse_choices(text: str, count: int):
    raw = str(text or "")
    tagged = re.search(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.I | re.S)
    candidate = tagged.group(1) if tagged else raw
    parsed = {}
    duplicates = set()
    for match in re.finditer(r"\bC\s*(\d+)\s*[:=\-]\s*([ABC])\b", candidate, flags=re.I):
        code = f"C{int(match.group(1))}"
        choice = match.group(2).upper()
        if code in parsed:
            duplicates.add(code)
        parsed[code] = choice
    expected = {f"C{i}" for i in range(1, count + 1)}
    errors = []
    if duplicates:
        errors.append("duplicate_ids")
    if set(parsed) != expected:
        errors.append("choice_id_set_mismatch")
    return parsed, errors


def reparse(saved, unit):
    choices, errors = parse_choices(saved.get("raw_output", ""), len(unit["items"]))
    decisions = []
    if not errors:
        for index, item in enumerate(unit["items"], 1):
            choice = choices[f"C{index}"]
            if choice == "C":
                decision = "uncertain"
            elif choice == item["original_option"]:
                decision = "original_supported"
            else:
                decision = "negation_supported"
            decisions.append({
                "source_claim_id": item["source_claim_id"],
                "claim_type": item["claim_type"],
                "choice": choice,
                "original_option": item["original_option"],
                "decision": decision,
            })
    saved["schema_valid"] = not errors
    saved["validation_errors"] = errors
    saved["decisions"] = decisions


def validate_model(path: Path):
    required = [path / "config.json", path / "model.safetensors.index.json"]
    required += [path / f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    missing = [str(item) for item in required if not item.is_file()]
    if missing:
        raise RuntimeError("Incomplete HumanOmniV2 checkpoint: " + ", ".join(missing))


def main(args):
    validate_model(args.model_path)
    annotation_path = args.s23e_root / "development_format_valid.jsonl"
    freeze = json.loads((args.s23e_root / "s23e_freeze_manifest.json").read_text(encoding="utf-8"))
    if s23f.sha256(annotation_path) != freeze["splits"]["development"]["format_valid_sha256"]:
        raise RuntimeError("S23E development hash mismatch")
    rows = s23f.load_jsonl(annotation_path)
    package_rows = s23f.load_jsonl(args.s23b_root / "s23b_development_annotation_manifest.jsonl")
    packages = {row["annotation_job_id"]: row for row in package_rows}
    selected, units = build_items(rows, packages, args.max_videos)
    units_by_id = {unit["unit_id"]: unit for unit in units}
    expected_ids = set(units_by_id)
    output = args.output_dir / "development_paired_calibration.json"
    results = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    for saved in results:
        unit = units_by_id.get(saved.get("unit_id"))
        if unit:
            reparse(saved, unit)
    if results:
        atomic_json(output, results)
    finished = {row.get("unit_id") for row in results}
    if len(finished) != len(results) or not finished <= expected_ids:
        raise RuntimeError("Invalid resume unit IDs")

    print("=" * 108)
    print("S23F-v4 — HUMANOMNIV2 PAIRED-CHOICE CALIBRATION")
    print("Development videos:", len(selected))
    print("Inference units:", len(units))
    print("Claims:", sum(len(unit["items"]) for unit in units))
    print("Resume units:", len(results))
    print("Original A/B positions are deterministically counterbalanced: YES")
    print("S23E hash verified: YES")
    print("Benchmark GT / questions / answers / solutions / predictions used: NO")

    processor = model = None
    if finished != expected_ids:
        processor = Qwen2_5OmniProcessor.from_pretrained(str(args.model_path), local_files_only=True)
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            str(args.model_path), torch_dtype=torch.bfloat16,
            attn_implementation=args.attention, local_files_only=True,
        )
        model.to(torch.device("cuda:0"))
        model.eval()

    for index, unit in enumerate(units, 1):
        if unit["unit_id"] in finished:
            continue
        try:
            messages, has_audio = build_messages(unit)
            audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
            prompt = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
            inputs = processor(text=prompt, audio=audios, images=images, videos=videos,
                               return_tensors="pt", padding=True, use_audio_in_video=False)
            inputs = inputs.to(model.device).to(model.dtype)
            with torch.inference_mode():
                generated = model.generate(**inputs, use_audio_in_video=False,
                                           max_new_tokens=args.max_new_tokens, do_sample=False)
            raw = processor.decode(generated[0, inputs.input_ids.shape[1]:],
                                   skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False).strip()
            saved = {
                "unit_id": unit["unit_id"],
                "annotation_job_id": unit["annotation_job_id"],
                "chunk_index": unit["chunk_index"],
                "claim_count": len(unit["items"]),
                "raw_output": raw,
                "has_audio": has_audio,
                "protocol": {
                    "judge": "HumanOmniV2", "model_path": str(args.model_path),
                    "paired_choice": True, "counterbalanced_order": True,
                    "do_sample": False, "benchmark_ground_truth_used": False,
                },
            }
            reparse(saved, unit)
            results.append(saved)
            finished.add(unit["unit_id"])
            atomic_json(output, results)
            print(f"[{index:03d}/{len(units):03d}] {unit['unit_id']} | schema={'YES' if saved['schema_valid'] else 'NO'}")
            del messages, audios, images, videos, inputs, generated
            gc.collect()
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as error:
            gc.collect()
            torch.cuda.empty_cache()
            raise RuntimeError(f"CUDA OOM at {unit['unit_id']}; rerun to resume") from error

    if finished != expected_ids:
        raise RuntimeError("Final calibration unit IDs mismatch")
    valid = [row for row in results if row["schema_valid"]]
    decisions = [item for row in valid for item in row["decisions"]]
    decision_counts = Counter(item["decision"] for item in decisions)
    choice_counts = Counter(item["choice"] for item in decisions)
    position_counts = Counter(item["original_option"] for item in decisions)
    schema_rate = len(valid) / len(results) if results else 0.0
    decisive = decision_counts["original_supported"] + decision_counts["negation_supported"]
    decisive_rate = decisive / len(decisions) if decisions else 0.0
    criteria = {
        "schema_valid_rate_at_least_95_percent": schema_rate >= 0.95,
        "at_least_20_parsed_claims": len(decisions) >= 20,
        "decisive_rate_at_least_70_percent": decisive_rate >= 0.70,
        "both_original_positions_represented": position_counts["A"] > 0 and position_counts["B"] > 0,
    }
    summary = {
        "status": "PASS" if all(criteria.values()) else "FAIL",
        "judge": "HumanOmniV2", "model_path": str(args.model_path),
        "development_videos": len(selected), "inference_units": len(results),
        "schema_valid_units": len(valid), "schema_valid_rate": schema_rate,
        "parsed_claims": len(decisions), "decision_counts": dict(decision_counts),
        "raw_choice_counts": dict(choice_counts), "original_position_counts": dict(position_counts),
        "decisive_rate": decisive_rate, "criteria": criteria,
        "judge_outputs_are_model_based_not_human_ground_truth": True,
        "benchmark_ground_truth_used": False,
    }
    atomic_json(args.output_dir / "development_paired_calibration_summary.json", summary)
    print("=" * 108)
    print("S23F-v4 HUMANOMNIV2 PAIRED CALIBRATION FINISHED")
    print("Schema valid units:", len(valid), "/", len(results), f"= {schema_rate:.4%}")
    print("Parsed claims:", len(decisions))
    print("Decisions:", dict(decision_counts))
    print("Raw choices:", dict(choice_counts))
    print("Original positions:", dict(position_counts))
    print("Decisive rate:", f"{decisive_rate:.4%}")
    print("CALIBRATION:", summary["status"])
    print("Benchmark GT used: NO")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_videos", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--model_path", type=Path, default=MODEL)
    parser.add_argument("--s23b_root", type=Path, default=S23B)
    parser.add_argument("--s23e_root", type=Path, default=S23E)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    parser.add_argument("--attention", choices=("flash_attention_2", "sdpa"),
                        default="flash_attention_2")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
