#!/usr/bin/env python3
"""S23F-v5: single-claim paired-choice calibration with HumanOmniV2.

Each inference asks one native A/B/C multiple-choice question: the frozen S23E
claim, its logical negation, or insufficient evidence. Original/negated A/B
positions are deterministically counterbalanced. Development data only; no
benchmark question, answer, option, solution, or prediction is read.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import json
import re
from collections import Counter
from pathlib import Path

import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

import S23F_run_semantic_evidence_judge as s23f
import S23F3_calibrate_humanomniv2_evidence_judge as s23f3
import S23F4_calibrate_humanomniv2_paired_choice as s23f4


ROOT = _thg.ROOT
MODEL = _thg.HUMAN
S23B = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
S23E = ROOT / "outputs/training/s23e_frozen_semantic_annotations_v1"
OUTPUT = ROOT / "outputs/training/s23f5_humanomniv2_single_choice_calibration_v1"

SYSTEM_PROMPT = """You are HumanOmniV2 acting as a strict multimodal evidence judge.
Understand the complete video, available audio, and labelled contact sheet before answering. Choose
the one option best supported by observable evidence. Select C when the evidence is insufficient or
ambiguous. Proximity alone does not prove interaction or intent. Return only one option letter inside
<answer> and </answer>. Do not answer any benchmark question."""


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_units(rows, packages, max_videos):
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
        for claim_index, claim in enumerate(claims):
            positive = s23f3.positive_statement(claim)
            negative = s23f3.negative_statement(positive)
            original_is_a = s23f4.original_is_a(claim["claim_id"])
            units.append({
                "unit_id": f"{job_id}:single:{claim_index}",
                "annotation_job_id": job_id,
                "source_claim_id": claim["claim_id"],
                "claim_type": claim["claim_type"],
                "original_option": "A" if original_is_a else "B",
                "negated_option": "B" if original_is_a else "A",
                "A": positive if original_is_a else negative,
                "B": negative if original_is_a else positive,
                "package": packages[job_id],
            })
    return selected, units


def build_messages(unit):
    package = unit["package"]
    video = Path(package["video_path"])
    sheet = Path(package["contact_sheet_path"])
    has_audio = s23f.video_has_audio(video)
    content = [{
        "type": "video", "video": str(video), "fps": s23f.VIDEO_FPS,
        "min_pixels": s23f.VIDEO_MIN_PIXELS, "max_pixels": s23f.VIDEO_MAX_PIXELS,
    }]
    if has_audio:
        content.append({"type": "audio", "audio": str(video)})
    question = (
        "Which option is best supported by the supplied video, audio, and labelled contact sheet?\n"
        f"A. {unit['A']}\n"
        f"B. {unit['B']}\n"
        "C. The available multimodal evidence is insufficient to decide between A and B.\n"
        "Provide only A, B, or C within the <answer> </answer> tags."
    )
    content.extend([
        {"type": "image", "image": str(sheet),
         "min_pixels": s23f.IMAGE_MIN_PIXELS, "max_pixels": s23f.IMAGE_MAX_PIXELS},
        {"type": "text", "text": question},
    ])
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ], has_audio


def parse_choice(text: str):
    raw = str(text or "")
    tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.I | re.S)
    candidates = tags[-1:] if tags else []
    for candidate in candidates:
        match = re.fullmatch(r"\s*(?:OPTION\s*)?([ABC])(?:[\s\.,;:]*)", candidate, flags=re.I)
        if match:
            return match.group(1).upper(), []
    return None, ["single_choice_not_found"]


def reparse(saved, unit):
    choice, errors = parse_choice(saved.get("raw_output", ""))
    if choice == "C":
        decision = "uncertain"
    elif choice == unit["original_option"]:
        decision = "original_supported"
    elif choice == unit["negated_option"]:
        decision = "negation_supported"
    else:
        decision = None
    saved["schema_valid"] = not errors
    saved["validation_errors"] = errors
    saved["choice"] = choice
    saved["decision"] = decision


def validate_model(path: Path):
    required = [path / "config.json", path / "model.safetensors.index.json"]
    required.extend(path / f"model-{index:05d}-of-00004.safetensors" for index in range(1, 5))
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
    selected, units = build_units(rows, packages, args.max_videos)
    units_by_id = {unit["unit_id"]: unit for unit in units}
    expected_ids = set(units_by_id)
    output = args.output_dir / "development_single_choice_calibration.json"
    results = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    for saved in results:
        unit = units_by_id.get(saved.get("unit_id"))
        if unit:
            reparse(saved, unit)
    if args.retry_invalid and results:
        invalid = [row for row in results if not row.get("schema_valid")]
        if invalid:
            audit_path = args.output_dir / "development_initial_invalid_before_retry.json"
            if not audit_path.exists():
                atomic_json(audit_path, invalid)
            results = [row for row in results if row.get("schema_valid")]
            print("Retry-invalid mode: preserving valid units and retrying", len(invalid))
    if results:
        atomic_json(output, results)
    finished = {row.get("unit_id") for row in results}
    if len(finished) != len(results) or not finished <= expected_ids:
        raise RuntimeError("Invalid resume unit IDs")

    print("=" * 108)
    print("S23F-v5 — HUMANOMNIV2 SINGLE-CHOICE CALIBRATION")
    print("Development videos:", len(selected))
    print("Single-claim inference units:", len(units))
    print("Resume units:", len(results))
    print("Original A/B positions deterministically counterbalanced: YES")
    print("S23E hash verified: YES")
    print("Benchmark GT / questions / answers / options / solutions / predictions used: NO")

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
                "source_claim_id": unit["source_claim_id"],
                "claim_type": unit["claim_type"],
                "original_option": unit["original_option"],
                "raw_output": raw,
                "has_audio": has_audio,
                "protocol": {
                    "judge": "HumanOmniV2", "model_path": str(args.model_path),
                    "single_claim_paired_choice": True, "counterbalanced_order": True,
                    "do_sample": False, "max_new_tokens": args.max_new_tokens,
                    "benchmark_ground_truth_used": False,
                },
            }
            reparse(saved, unit)
            results.append(saved)
            finished.add(unit["unit_id"])
            atomic_json(output, results)
            print(f"[{index:03d}/{len(units):03d}] {unit['unit_id']} | choice={saved['choice']} | schema={'YES' if saved['schema_valid'] else 'NO'}")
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
    decisions = Counter(row["decision"] for row in valid)
    choices = Counter(row["choice"] for row in valid)
    positions = Counter(row["original_option"] for row in valid)
    schema_rate = len(valid) / len(results) if results else 0.0
    decisive = decisions["original_supported"] + decisions["negation_supported"]
    decisive_rate = decisive / len(valid) if valid else 0.0
    criteria = {
        "schema_valid_rate_at_least_95_percent": schema_rate >= 0.95,
        "at_least_20_parsed_claims": len(valid) >= 20,
        "decisive_rate_at_least_70_percent": decisive_rate >= 0.70,
        "both_original_positions_represented": positions["A"] > 0 and positions["B"] > 0,
    }
    summary = {
        "status": "PASS" if all(criteria.values()) else "FAIL",
        "judge": "HumanOmniV2", "model_path": str(args.model_path),
        "development_videos": len(selected), "inference_units": len(results),
        "schema_valid_units": len(valid), "schema_valid_rate": schema_rate,
        "decision_counts": dict(decisions), "raw_choice_counts": dict(choices),
        "original_position_counts": dict(positions), "decisive_rate": decisive_rate,
        "criteria": criteria,
        "judge_outputs_are_model_based_not_human_ground_truth": True,
        "benchmark_ground_truth_used": False,
    }
    atomic_json(args.output_dir / "development_single_choice_calibration_summary.json", summary)
    print("=" * 108)
    print("S23F-v5 HUMANOMNIV2 SINGLE-CHOICE CALIBRATION FINISHED")
    print("Schema valid units:", len(valid), "/", len(results), f"= {schema_rate:.4%}")
    print("Decisions:", dict(decisions))
    print("Raw choices:", dict(choices))
    print("Original positions:", dict(positions))
    print("Decisive rate:", f"{decisive_rate:.4%}")
    print("CALIBRATION:", summary["status"])
    print("Benchmark GT used: NO")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_videos", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument(
        "--retry_invalid",
        action="store_true",
        help="Archive and rerun only previously invalid/truncated units.",
    )
    parser.add_argument("--model_path", type=Path, default=MODEL)
    parser.add_argument("--s23b_root", type=Path, default=S23B)
    parser.add_argument("--s23e_root", type=Path, default=S23E)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    parser.add_argument("--attention", choices=("flash_attention_2", "sdpa"), default="flash_attention_2")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
