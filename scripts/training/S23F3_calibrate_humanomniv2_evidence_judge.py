#!/usr/bin/env python3
"""S23F-v3: HumanOmniV2 calibration for semantic evidence verification.

This is a development-only gate. It evaluates frozen S23E pseudo-annotation
claims and matched logical-negation controls with the official HumanOmniV2
checkpoint. It never reads benchmark questions, answers, solutions, options,
or prior predictions.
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
from transformers import (
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)

import S23F_run_semantic_evidence_judge as s23f


ROOT = _thg.ROOT
MODEL = _thg.HUMAN
S23B = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
S23E = ROOT / "outputs/training/s23e_frozen_semantic_annotations_v1"
OUTPUT = ROOT / "outputs/training/s23f3_humanomniv2_calibration_v1"

CHUNK_SIZE = 4
VERDICTS = {"supported", "unsupported", "uncertain"}

SYSTEM_PROMPT = """You are HumanOmniV2 acting as a strict multimodal evidence judge.
First understand the complete video, its available audio, and the labelled contact sheet. Then judge
each statement independently. Use supported only when the statement is directly supported by visible
or audible evidence; use unsupported when the evidence contradicts it; use uncertain when evidence is
insufficient or ambiguous. Proximity alone does not establish interaction or intent. Do not infer a
person's internal state without observable behavioral, facial, spoken, or contextual evidence.
Return the requested JSON inside <answer> and </answer>. Do not answer any benchmark question."""


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def extract_json(text: str):
    """Extract the first balanced JSON object, including from HumanOmni tags."""
    text = str(text or "").strip()
    answer = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.I | re.S)
    if answer:
        text = answer.group(1).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    start = text.find("{")
    if start < 0:
        return None
    depth, quoted, escaped = 0, False, False
    for index in range(start, len(text)):
        character = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        else:
            if character == '"':
                quoted = True
            elif character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:index + 1])
                        return value if isinstance(value, dict) else None
                    except Exception:
                        return None
    return None


def normalize_and_validate(value, expected_codes):
    actions = []
    if not isinstance(value, dict):
        return value, actions, ["root_not_object"]
    value = dict(value)
    judgments = value.get("judgments")
    if judgments is None and "claims" in value:
        judgments = value.pop("claims")
        value["judgments"] = judgments
        actions.append("claims_key_to_judgments")
    if isinstance(judgments, dict):
        converted = []
        for code, item in judgments.items():
            if isinstance(item, str):
                converted.append({"id": code, "verdict": item, "reason": ""})
            elif isinstance(item, dict):
                copied = dict(item)
                copied.setdefault("id", code)
                converted.append(copied)
        judgments = converted
        value["judgments"] = judgments
        actions.append("judgment_mapping_to_list")
    if not isinstance(judgments, list):
        return value, actions, ["judgments_not_list"]

    errors, seen = [], set()
    for index, item in enumerate(judgments):
        if not isinstance(item, dict):
            errors.append(f"judgment_{index}_not_object")
            continue
        code = str(item.get("id", item.get("claim_id", ""))).strip().upper()
        verdict = str(item.get("verdict", "")).strip().lower()
        item["id"], item["verdict"] = code, verdict
        if code not in expected_codes:
            errors.append(f"judgment_{index}_unknown_id")
        if code in seen:
            errors.append(f"judgment_{index}_duplicate_id")
        seen.add(code)
        if verdict not in VERDICTS:
            errors.append(f"judgment_{index}_invalid_verdict")
    if seen != expected_codes:
        errors.append("judgment_id_set_mismatch")
    return value, actions, sorted(set(errors))


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def time_phrase(content) -> str:
    start = content.get("start", content.get("start_time", content.get("start_ratio")))
    end = content.get("end", content.get("end_time", content.get("end_ratio")))
    if start is None and end is None:
        return ""
    return f" during normalized time {start} to {end}"


def positive_statement(claim) -> str:
    kind = claim.get("claim_type", "claim")
    content = claim.get("content", {})
    if not isinstance(content, dict):
        return str(content)
    node = content.get("node_id", content.get("person_id", "the referenced person"))
    if kind == "visible_attribute":
        return f"{node} visibly has the attribute: {content.get('attribute', '')}."
    if kind == "emotion_segment":
        emotion = content.get("emotion", content.get("label", content.get("state", "")))
        return f"{node} visibly or audibly expresses {emotion}{time_phrase(content)}."
    if kind == "action_segment":
        action = content.get("action", content.get("label", content.get("description", "")))
        return f"{node} performs the action: {action}{time_phrase(content)}."
    if kind == "interaction":
        subject = content.get("subject", content.get("subject_id", "a referenced person"))
        obj = content.get("object", content.get("object_id", "another referenced entity"))
        relation = content.get("interaction", content.get("relation", content.get("description", "")))
        return f"{subject} interacts with {obj} as follows: {relation}{time_phrase(content)}."
    if kind == "intent_hypothesis":
        person = content.get("person", content.get("person_id", content.get("node_id", node)))
        intent = content.get("intent", content.get("hypothesis", content.get("description", "")))
        return f"Observable multimodal evidence supports the hypothesis that {person} intends to {intent}{time_phrase(content)}."
    return f"The following structured claim is true in the video: {compact(content)}."


def negative_statement(statement: str) -> str:
    return "It is false that " + statement[0].lower() + statement[1:]


def chunks(items, size):
    return [items[index:index + size] for index in range(0, len(items), size)]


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
        for chunk_index, claim_chunk in enumerate(chunks(claims, CHUNK_SIZE)):
            positives = []
            negatives = []
            for claim in claim_chunk:
                statement = positive_statement(claim)
                common = {
                    "source_claim_id": claim["claim_id"],
                    "claim_type": claim["claim_type"],
                }
                positives.append({**common, "statement": statement})
                negatives.append({**common, "statement": negative_statement(statement)})
            for mode, statements in (
                ("positive", positives),
                ("negative_control", negatives),
            ):
                units.append({
                    "unit_id": f"{job_id}:{mode}:{chunk_index}",
                    "annotation_job_id": job_id,
                    "mode": mode,
                    "chunk_index": chunk_index,
                    "statements": statements,
                    "package": packages[job_id],
                })
    return selected, units


def build_messages(unit):
    package = unit["package"]
    video = Path(package["video_path"])
    sheet = Path(package["contact_sheet_path"])
    audio_available = s23f.video_has_audio(video)
    displayed = [
        {"id": f"C{index}", "statement": item["statement"]}
        for index, item in enumerate(unit["statements"], 1)
    ]
    content = [{
        "type": "video",
        "video": str(video),
        "fps": s23f.VIDEO_FPS,
        "min_pixels": s23f.VIDEO_MIN_PIXELS,
        "max_pixels": s23f.VIDEO_MAX_PIXELS,
    }]
    if audio_available:
        content.append({"type": "audio", "audio": str(video)})
    content.extend([
        {
            "type": "image",
            "image": str(sheet),
            "min_pixels": s23f.IMAGE_MIN_PIXELS,
            "max_pixels": s23f.IMAGE_MAX_PIXELS,
        },
        {
            "type": "text",
            "text": (
                f"Calibration mode: {unit['mode']}. Judge all statements independently. "
                "Copy each short ID exactly once. Return only "
                "<answer>{\"judgments\":[{\"id\":\"C1\",\"verdict\":"
                "\"supported|unsupported|uncertain\",\"reason\":\"brief observable reason\"}]}</answer>.\n"
                "Statements:\n" + compact(displayed)
            ),
        },
    ])
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ], audio_available


def parse_saved_result(saved, unit):
    expected = {f"C{i}" for i in range(1, len(unit["statements"]) + 1)}
    parsed, actions, errors = normalize_and_validate(
        extract_json(saved.get("raw_output", "")), expected
    )
    judgments = []
    if not errors:
        indexed = {item["id"]: item for item in parsed["judgments"]}
        for index, statement in enumerate(unit["statements"], 1):
            item = indexed[f"C{index}"]
            judgments.append({
                "source_claim_id": statement["source_claim_id"],
                "claim_type": statement["claim_type"],
                "verdict": item["verdict"],
                "reason": str(item.get("reason", "")),
            })
    saved["schema_valid"] = not errors
    saved["validation_errors"] = errors
    saved["normalization_actions"] = actions
    saved["judgments"] = judgments


def validate_paths(args):
    required_model_files = [
        args.model_path / "config.json",
        args.model_path / "model.safetensors.index.json",
        *[args.model_path / f"model-{index:05d}-of-00004.safetensors" for index in range(1, 5)],
    ]
    missing = [str(path) for path in required_model_files if not path.is_file()]
    if missing:
        raise RuntimeError("Incomplete HumanOmniV2 checkpoint: " + ", ".join(missing))


def main(args):
    validate_paths(args)
    annotation_path = args.s23e_root / "development_format_valid.jsonl"
    freeze = json.loads(
        (args.s23e_root / "s23e_freeze_manifest.json").read_text(encoding="utf-8")
    )
    if s23f.sha256(annotation_path) != freeze["splits"]["development"]["format_valid_sha256"]:
        raise RuntimeError("S23E development hash mismatch")
    rows = s23f.load_jsonl(annotation_path)
    package_rows = s23f.load_jsonl(
        args.s23b_root / "s23b_development_annotation_manifest.jsonl"
    )
    packages = {row["annotation_job_id"]: row for row in package_rows}
    selected, units = build_units(rows, packages, args.max_videos)
    units_by_id = {unit["unit_id"]: unit for unit in units}
    expected_unit_ids = set(units_by_id)
    output = args.output_dir / "development_calibration.json"
    results = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []

    for saved in results:
        unit = units_by_id.get(saved.get("unit_id"))
        if unit is not None:
            parse_saved_result(saved, unit)
    if results:
        atomic_json(output, results)
    finished = {row.get("unit_id") for row in results}
    if len(finished) != len(results) or not finished <= expected_unit_ids:
        raise RuntimeError("Invalid resume unit IDs")

    print("=" * 108)
    print("S23F-v3 — HUMANOMNIV2 EVIDENCE-JUDGE CALIBRATION")
    print("Development videos:", len(selected))
    print("Chunk size:", CHUNK_SIZE)
    print("Inference units:", len(units))
    print("Resume units:", len(results))
    print("Model:", args.model_path)
    print("S23E hash verified: YES")
    print("Benchmark GT / questions / answers / solutions / predictions used: NO")

    processor = model = None
    if finished != expected_unit_ids:
        processor = Qwen2_5OmniProcessor.from_pretrained(
            str(args.model_path), local_files_only=True
        )
        # Match the official HumanOmniV2 evaluator: initialize first and then
        # move the complete thinker (including its audio tower) onto one GPU.
        # device_map="cuda" can leave the audio submodule on CPU, where
        # FlashAttention has no kernel.
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            str(args.model_path),
            torch_dtype=torch.bfloat16,
            attn_implementation=args.attention,
            local_files_only=True,
        )
        model.to(torch.device("cuda:0"))
        model.eval()

    for index, unit in enumerate(units, 1):
        if unit["unit_id"] in finished:
            continue
        try:
            messages, audio_available = build_messages(unit)
            audios, images, videos = process_mm_info(
                messages, use_audio_in_video=False
            )
            prompt = processor.apply_chat_template(
                [messages], tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=prompt,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            )
            inputs = inputs.to(model.device).to(model.dtype)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    use_audio_in_video=False,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            raw_output = processor.decode(
                generated[0, inputs.input_ids.shape[1]:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            saved = {
                "unit_id": unit["unit_id"],
                "annotation_job_id": unit["annotation_job_id"],
                "mode": unit["mode"],
                "chunk_index": unit["chunk_index"],
                "claim_count": len(unit["statements"]),
                "raw_output": raw_output,
                "has_audio": audio_available,
                "protocol": {
                    "judge": "HumanOmniV2",
                    "model_path": str(args.model_path),
                    "adapter_used": False,
                    "do_sample": False,
                    "benchmark_ground_truth_used": False,
                },
            }
            parse_saved_result(saved, unit)
            results.append(saved)
            finished.add(unit["unit_id"])
            atomic_json(output, results)
            print(
                f"[{index:03d}/{len(units):03d}] {unit['unit_id']} | "
                f"schema={'YES' if saved['schema_valid'] else 'NO'}"
            )
            del messages, audios, images, videos, inputs, generated
            gc.collect()
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as error:
            gc.collect()
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA OOM at {unit['unit_id']}; rerun the identical command to resume"
            ) from error

    if finished != expected_unit_ids:
        raise RuntimeError("Final calibration unit IDs mismatch")

    valid = [row for row in results if row["schema_valid"]]
    positive, negative = {}, {}
    for row in valid:
        destination = positive if row["mode"] == "positive" else negative
        for judgment in row["judgments"]:
            destination[judgment["source_claim_id"]] = judgment["verdict"]
    paired_ids = set(positive) & set(negative)
    positive_counts = Counter(positive.values())
    negative_counts = Counter(negative.values())
    supported_pairs = [cid for cid in paired_ids if positive[cid] == "supported"]
    rejected_negations = [
        cid for cid in supported_pairs if negative[cid] == "unsupported"
    ]
    schema_rate = len(valid) / len(results) if results else 0.0
    rejection_rate = (
        len(rejected_negations) / len(supported_pairs) if supported_pairs else 0.0
    )
    criteria = {
        "schema_valid_rate_at_least_95_percent": schema_rate >= 0.95,
        "negation_rejection_among_supported_at_least_80_percent": rejection_rate >= 0.80,
        "at_least_20_paired_claims": len(paired_ids) >= 20,
    }
    summary = {
        "status": "PASS" if all(criteria.values()) else "FAIL",
        "judge": "HumanOmniV2",
        "model_path": str(args.model_path),
        "development_videos": len(selected),
        "inference_units": len(results),
        "schema_valid_units": len(valid),
        "schema_valid_rate": schema_rate,
        "paired_claims": len(paired_ids),
        "positive_verdicts": dict(positive_counts),
        "negative_control_verdicts": dict(negative_counts),
        "positive_supported_with_pair": len(supported_pairs),
        "supported_positive_with_rejected_negation": len(rejected_negations),
        "negation_rejection_rate": rejection_rate,
        "criteria": criteria,
        "annotator_and_judge_share_qwen2_5_omni_architecture_family": True,
        "judge_uses_separately_trained_humanomniv2_checkpoint": True,
        "negative_controls_are_calibration_controls_not_human_ground_truth": True,
        "benchmark_ground_truth_used": False,
    }
    atomic_json(args.output_dir / "development_calibration_summary.json", summary)
    print("=" * 108)
    print("S23F-v3 HUMANOMNIV2 CALIBRATION FINISHED")
    print("Schema valid units:", len(valid), "/", len(results), f"= {schema_rate:.4%}")
    print("Paired claims:", len(paired_ids))
    print("Positive verdicts:", dict(positive_counts))
    print("Negative-control verdicts:", dict(negative_counts))
    print("Negation rejection among supported positives:", f"{rejection_rate:.4%}")
    print("CALIBRATION:", summary["status"])
    print("Benchmark GT used: NO")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_videos", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--model_path", type=Path, default=MODEL)
    parser.add_argument("--s23b_root", type=Path, default=S23B)
    parser.add_argument("--s23e_root", type=Path, default=S23E)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    parser.add_argument(
        "--attention",
        choices=("flash_attention_2", "sdpa"),
        default="flash_attention_2",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
