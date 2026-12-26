#!/usr/bin/env python3
"""S20: matched frozen/task-LoRA/graph-LoRA IntentBench inference.

Inference never reads answer, final_answer, solution, correctness or prediction
fields. Accuracy scoring is deliberately deferred to S21.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import av
import torch
from peft import PeftModel
from qwen_omni_utils import process_mm_info
from transformers import (
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)


ROOT = _thg.ROOT
MODEL_PATH = _thg.OMNI
MANIFEST_PATH = (
    ROOT / "outputs/intentbench/s18_frozen_manifest/"
    "intentbench_s18_inference_safe_2689.json"
)
GRAPH_ROOT = ROOT / "outputs/intentbench/s19_scene_graph_v1"
TASK_ADAPTER = ROOT / "outputs/training/formal_v1/task_lora/adapter"
GRAPH_ADAPTER = ROOT / "outputs/training/formal_v1/graph_lora/adapter"
OUTPUT_ROOT = ROOT / "outputs/intentbench/s20_matched_inference"

EXPECTED_FULL_ROWS = 2689
EXPECTED_VALID_ROWS = 2688
EXCLUDED_SAMPLE_IDS = {"IntentBench_002675"}
EXCLUDED_TASK_IDS = {"ibg_1d06b30b4852d9d7"}
VALID_CONDITIONS = {"frozen", "task_lora", "graph_lora", "graph_sft_shuffled_graph"}
FORBIDDEN_FIELDS = {
    "answer", "final_answer", "solution", "clean_list",
    "prediction", "correctness",
}

# Exactly matched to S16/S17.
VIDEO_FPS = 0.25
VIDEO_MIN_PIXELS = 28 * 28
VIDEO_MAX_PIXELS = 196 * 196
MAX_GRAPH_CHARACTERS = 12000
OPTION_LABELS = tuple("ABCDEF")
DEFAULT_MAX_NEW_TOKENS = 32

SYSTEM_PROMPT = """
You are a video understanding assistant.

Analyze the provided video, audio, question, options, and auxiliary
structured visual evidence carefully.

The structured evidence is uncertain supporting evidence. Prefer the
original video and audio whenever the auxiliary evidence is ambiguous.

Return only the selected option letter or letters from A to F.
If multiple options are correct, separate them with commas.
Do not provide explanations.
""".strip()

MDPE_SYSTEM_PROMPT = """
You are a video understanding assistant.

Analyze the provided video, audio, question, and auxiliary structured
visual evidence carefully. The structured evidence is uncertain supporting
evidence. Prefer the original video and audio whenever it is ambiguous.

Determine whether the person is lying while answering the stated question.
Return only Yes or No. Do not provide explanations.
""".strip()


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def atomic_save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2)
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while True:
            block = file.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def extract_rows(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("samples", "rows", "items", "manifest", "inference_samples"):
            if isinstance(data.get(key), list):
                return data[key]
    raise RuntimeError("Cannot locate the row list in the S18 manifest.")


def assert_no_forbidden_fields(value, location="root"):
    if isinstance(value, dict):
        bad = sorted(set(value) & FORBIDDEN_FIELDS)
        if bad:
            raise RuntimeError(f"Forbidden inference fields at {location}: {bad}")
        for key, child in value.items():
            assert_no_forbidden_fields(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_no_forbidden_fields(child, f"{location}[{index}]")


def first_present(row, names, required=True):
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return value
    if required:
        raise RuntimeError(f"Missing required field; tried {names}")
    return ""


def resolve_video_path(row):
    raw = first_present(
        row,
        ("video_path", "video_abs_path", "resolved_video_path", "local_video_path", "video"),
    )
    path = Path(str(raw))
    if path.is_file():
        return path.resolve()
    if not path.is_absolute():
        candidates = [
            ROOT / path,
            _thg.INTENT / path,
            _thg.INTENT / 'videos' / path,
        ]
        found = [candidate for candidate in candidates if candidate.is_file()]
        if len(found) == 1:
            return found[0].resolve()
    raise RuntimeError(f"Cannot resolve video: {raw}")


def format_options(options):
    if not isinstance(options, list) or not 2 <= len(options) <= 6:
        raise RuntimeError(f"Expected 2-6 options, found {type(options)} / {len(options) if isinstance(options, list) else 'N/A'}")
    lines = []
    for index, option in enumerate(options):
        label = OPTION_LABELS[index]
        text = str(option).strip()
        if re.match(rf"^\s*{label}\s*[\.\):\-]", text, flags=re.I):
            lines.append(text)
        else:
            lines.append(f"{label}. {text}")
    return "\n".join(lines)


def normalize_option_set(letters):
    valid = {letter for letter in letters if letter in OPTION_LABELS}
    return [letter for letter in OPTION_LABELS if letter in valid]


def extract_option_set(text):
    """The frozen, GT-independent S07 conservative parser."""
    text = str(text or "").strip()
    if not text:
        return None
    upper = text.upper()
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if first_line:
        first_upper = re.sub(r"[\.\)\:]\s*$", "", first_line.upper()).strip()
        letters = re.findall(r"(?<![A-Z])([A-F])(?![A-Z])", first_upper)
        if letters:
            residue = re.sub(r"(?<![A-Z])[A-F](?![A-Z])", "", first_upper)
            residue = re.sub(r"\bAND\b", "", residue)
            residue = re.sub(r"[\s,;/&+]+", "", residue)
            if residue == "":
                result = normalize_option_set(letters)
                if result:
                    return result
    exact = re.fullmatch(
        r"\s*([A-F])(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)([A-F])"
        r"(?:(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)([A-F]))?"
        r"(?:(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)([A-F]))?"
        r"(?:(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)([A-F]))?"
        r"(?:(?:\s*[,;/&+]\s*|\s+AND\s+|\s+)([A-F]))?\s*[\.\)]?\s*",
        upper,
    )
    if exact:
        result = normalize_option_set([x for x in exact.groups() if x])
        return result or None
    single = re.fullmatch(r"\s*([A-F])[\.\)\:\s]*", upper)
    if single:
        return [single.group(1)]
    patterns = [
        r"(?:FINAL\s+ANSWER|ANSWER|ANSWERS|SELECTED\s+OPTIONS?|OPTIONS?)\s*(?:IS|ARE|:)?\s*"
        r"([A-F](?:\s*(?:,|;|/|&|\+|AND|\s)\s*[A-F]){0,5})",
        r"(?:I\s+SELECT|I\s+CHOOSE|SELECT|CHOOSE)\s+"
        r"([A-F](?:\s*(?:,|;|/|&|\+|AND|\s)\s*[A-F]){0,5})",
    ]
    for pattern in patterns:
        match = re.search(pattern, upper)
        if match:
            result = normalize_option_set(re.findall(r"(?<![A-Z])([A-F])(?![A-Z])", match.group(1)))
            if result:
                return result
    letters = re.findall(r"(?<![A-Z])([A-F])(?![A-Z])", upper)
    result = normalize_option_set(letters)
    if not result:
        return None
    cleaned = re.sub(r"(?<![A-Z])[A-F](?![A-Z])", "", upper)
    cleaned = re.sub(r"[\s,\.;:/&+\-\(\)\[\]]+", "", cleaned)
    if cleaned in {"", "ANSWER", "ANSWERS", "FINALANSWER", "OPTION", "OPTIONS", "SELECT", "SELECTED", "AND"}:
        return result
    return None


def extract_yes_no(text):
    """GT-independent conservative parser for MDPE deception judgments."""
    text = str(text or "").strip()
    if not text:
        return None
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    cleaned = re.sub(r"^\s*(?:FINAL\s+ANSWER|ANSWER)\s*[:\-]?\s*", "", first_line, flags=re.I)
    cleaned = re.sub(r"[\.\)\:]\s*$", "", cleaned).strip()
    match = re.fullmatch(r"(?:<answer>\s*)?(YES|NO)(?:\s*</answer>)?", cleaned, flags=re.I)
    if match:
        return match.group(1).capitalize()
    tag = re.search(r"<answer>\s*(YES|NO)\s*</answer>", text, flags=re.I)
    return tag.group(1).capitalize() if tag else None


def check_video_has_audio(video_path):
    try:
        container = av.open(str(video_path))
        try:
            return any(stream.type == "audio" for stream in container.streams)
        finally:
            container.close()
    except Exception:
        return False


def build_graph_text(graph_row):
    """Convert S19 tracks/relations to the compact schema seen by Graph-LoRA."""
    graph = graph_row.get("scene_graph", {})
    person_nodes = [node for node in graph.get("nodes", []) if node.get("node_type") == "person"]
    visual_nodes = []
    grouped_by_category = defaultdict(list)
    for node in person_nodes:
        temporal = node.get("temporal_info", {})
        quality = node.get("visual_quality", {})
        node_id = str(node.get("node_id", ""))
        category = str(node.get("category", "person"))
        visual_nodes.append({
            "visual_node_id": node_id,
            "num_observations": temporal.get("num_frames", 0),
            "first_frame": temporal.get("first_frame", -1),
            "last_frame": temporal.get("last_frame", -1),
            "coverage_ratio": temporal.get("coverage_ratio", 0),
            "quality_score": quality.get("quality_score", 0),
        })
        grouped_by_category[category].append(node_id)

    groundings = []
    for index, (category, node_ids) in enumerate(sorted(grouped_by_category.items()), 1):
        weight = round(1.0 / len(node_ids), 6)
        groundings.append({
            "referent_id": f"visual_referent_{index}",
            "canonical_description": category,
            "entity_type": "person",
            "number": "singular" if len(node_ids) == 1 else "ambiguous",
            "grounding_basis": "question_prompt_and_sam3_track",
            "hard_identity_assignment": False,
            "visual_node_distribution": [
                {"visual_node_id": node_id, "weight": weight}
                for node_id in node_ids
            ],
        })

    pair_groups = defaultdict(dict)
    for relation in graph.get("relations", []):
        subject = relation.get("subject")
        obj = relation.get("object")
        name = relation.get("relation")
        if not subject or not obj or obj == "scene_1":
            continue
        pair_groups[(subject, obj)][name] = relation.get("evidence", {})
    pair_geometry = []
    for (first, second), relations in sorted(pair_groups.items()):
        distance_evidence = next(iter(relations.values()), {})
        pair_geometry.append({
            "status": "ok",
            "referent_a": first,
            "referent_b": second,
            "aggregated_geometry": {
                "expected_co_visible_ratio": relations.get("co_present", {}).get("support_fraction"),
                "expected_mean_normalized_distance": distance_evidence.get("mean_normalized_center_distance"),
                "probability_first_left_of_second": relations.get("left_of", {}).get("support_fraction", 0),
                "probability_first_right_of_second": relations.get("right_of", {}).get("support_fraction", 0),
                "probability_first_above_second": relations.get("above", {}).get("support_fraction", 0),
                "probability_first_below_second": relations.get("below", {}).get("support_fraction", 0),
                "near_support": relations.get("near", {}).get("support_fraction", 0),
                "far_support": relations.get("far", {}).get("support_fraction", 0),
            },
        })

    payload = {
        "evidence_status": "available" if visual_nodes else "no_reliable_person_track",
        "visual_nodes": visual_nodes,
        "referent_grounding": groundings,
        "referent_pair_geometry": pair_geometry,
    }
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    if len(serialized) > MAX_GRAPH_CHARACTERS:
        serialized = serialized[:MAX_GRAPH_CHARACTERS] + "\n[TRUNCATED]"
    return "Auxiliary structured visual evidence:\n" + serialized


def build_user_text(sample, graph_text):
    if sample["task_format"] == "mdpe_yes_no":
        return (
            "Question:\n" + sample["problem"] + "\n\n"
            + graph_text + "\n\n"
            "Determine whether the person is lying while answering the stated question. "
            "Return only Yes or No. Do not provide explanations."
        )
    return (
        "Question:\n" + sample["problem"] + "\n\n"
        "Options:\n" + format_options(sample["options"]) + "\n\n"
        + graph_text + "\n\n"
        "Select all correct options. Return only the selected option letter or letters "
        "from A to F. If multiple options are correct, separate them with commas. "
        "Do not provide explanations."
    )


def prepare_samples(args):
    manifest = load_json(args.manifest)
    assert_no_forbidden_fields(manifest)
    rows = extract_rows(manifest)
    if len(rows) != EXPECTED_FULL_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_FULL_ROWS} S18 rows, found {len(rows)}")
    graph_files = {path.stem: path for path in Path(args.graph_root, "graphs").glob("*.json")}
    prepared = []
    seen = set()
    for row in rows:
        sample_id = str(first_present(row, ("sample_id", "qid", "id")))
        if sample_id in seen:
            raise RuntimeError(f"Duplicate sample ID: {sample_id}")
        seen.add(sample_id)
        if sample_id in EXCLUDED_SAMPLE_IDS:
            continue
        question = str(first_present(row, ("question", "problem", "query"))).strip()
        dataset = str(first_present(row, ("dataset", "source", "subset"), required=False) or "IntentBench")
        problem_type = str(row.get("problem_type") or "")
        raw_options = row.get("options", row.get("choices"))
        if dataset == "MDPE" or problem_type == "judge":
            if raw_options is not None:
                raise RuntimeError(f"MDPE must have options=None: {sample_id}")
            task_format = "mdpe_yes_no"
            options = None
        else:
            if not isinstance(raw_options, list) or not 2 <= len(raw_options) <= 6:
                raise RuntimeError(f"Invalid choice options: {sample_id}")
            task_format = "emer_multilabel" if dataset == "EMER" else "social_single_choice"
            options = list(raw_options)
        graph_path = graph_files.get(sample_id)
        if graph_path is None:
            raise RuntimeError(f"Missing S19 graph: {sample_id}")
        graph_row = load_json(graph_path)
        assert_no_forbidden_fields(graph_row, f"graph.{sample_id}")
        graph_text = build_graph_text(graph_row) if args.condition in {"graph_lora", "graph_sft_shuffled_graph"} else ""
        prepared.append({
            "sample_id": sample_id,
            "dataset": dataset,
            "problem": question,
            "options": options,
            "task_format": task_format,
            "video_path": str(resolve_video_path(row)),
            "graph_text": graph_text,
            "graph_sha256": file_sha256(graph_path),
        })
    if len(prepared) != EXPECTED_VALID_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_VALID_ROWS} valid rows, found {len(prepared)}")
    counts = Counter(sample["dataset"] for sample in prepared)
    if counts != Counter({"Socialiq": 2356, "EMER": 133, "MDPE": 199}):
        raise RuntimeError(f"Unexpected dataset counts: {dict(counts)}")
    if args.smoke_all_formats:
        selected = []
        for task_format in (
            "social_single_choice",
            "emer_multilabel",
            "mdpe_yes_no",
        ):
            selected.append(next(
                sample for sample in prepared
                if sample["task_format"] == task_format
            ))
        prepared = selected
    elif args.max_samples is not None:
        if args.max_samples <= 0:
            raise RuntimeError("--max_samples must be positive")
        prepared = prepared[:args.max_samples]
    return prepared


def build_messages(sample):
    video_path = Path(sample["video_path"])
    content = [{
        "type": "video", "video": str(video_path), "fps": VIDEO_FPS,
        "min_pixels": VIDEO_MIN_PIXELS, "max_pixels": VIDEO_MAX_PIXELS,
    }]
    has_audio = check_video_has_audio(video_path)
    if has_audio:
        content.append({"type": "audio", "audio": str(video_path)})
    content.append({"type": "text", "text": build_user_text(sample, sample["graph_text"])})
    system_prompt = MDPE_SYSTEM_PROMPT if sample["task_format"] == "mdpe_yes_no" else SYSTEM_PROMPT
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]
    return messages, has_audio


def load_model(args):
    base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(args.model_path), torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa", local_files_only=True,
    )
    if args.condition == "frozen":
        model = base
        adapter_path = None
    else:
        adapter_path = args.task_adapter if args.condition == "task_lora" else args.graph_adapter
        if not Path(adapter_path, "adapter_config.json").is_file():
            raise RuntimeError(f"Adapter is missing or incomplete: {adapter_path}")
        model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=False)
    model.eval()
    return model, adapter_path


def output_path_for(args):
    if args.output_path:
        return Path(args.output_path)
    if args.max_samples is None and not args.smoke_all_formats:
        return Path(args.output_root) / "formal_v1" / f"{args.condition}_2688.json"
    if args.smoke_all_formats:
        return Path(args.output_root) / "smoke_all_formats" / f"{args.condition}_3.json"
    return Path(args.output_root) / "smoke" / f"{args.condition}_{args.max_samples}.json"


def main(args):
    if args.condition not in VALID_CONDITIONS:
        raise RuntimeError(f"Invalid condition: {args.condition}")
    samples = prepare_samples(args)
    if args.preflight_only:
        print("=" * 100)
        print("S20 CPU PREFLIGHT")
        print("Condition:", args.condition)
        print("Valid samples:", len(samples))
        print("Dataset counts:", dict(Counter(x["dataset"] for x in samples)))
        print("Task formats:", dict(Counter(x["task_format"] for x in samples)))
        print("Graph supplied:", "YES" if args.condition in {"graph_lora", "graph_sft_shuffled_graph"} else "NO")
        if args.condition in {"graph_lora", "graph_sft_shuffled_graph"}:
            lengths = [len(x["graph_text"]) for x in samples]
            print("Graph characters min/max:", min(lengths), "/", max(lengths))
        print("GT / solution read: NO")
        print("[PASS] Preflight completed without loading the model.")
        return
    output_path = output_path_for(args)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        results = load_json(output_path)
        if not isinstance(results, list):
            raise RuntimeError("Existing output is not a list")
    else:
        results = []
    expected_ids = [sample["sample_id"] for sample in samples]
    expected_id_set = set(expected_ids)
    finished = set()
    for row in results:
        if row.get("condition") != args.condition:
            raise RuntimeError("Existing output contains a different condition")
        sample_id = row.get("id")
        if not sample_id or sample_id not in expected_id_set or sample_id in finished:
            raise RuntimeError(f"Invalid/duplicate existing result ID: {sample_id}")
        finished.add(sample_id)

    print("=" * 100)
    print("S20 — FROZEN INTENTBENCH MATCHED INFERENCE")
    print("Condition:", args.condition)
    print("Requested samples:", len(samples))
    print("Resume results:", len(finished))
    print("Graph supplied:", "YES" if args.condition in {"graph_lora", "graph_sft_shuffled_graph"} else "NO")
    print("GT / solution read: NO")
    print("Accuracy scored: NO")

    processor = Qwen2_5OmniProcessor.from_pretrained(
        str(args.model_path), local_files_only=True,
    )
    model, adapter_path = load_model(args)

    for sample_index, sample in enumerate(samples, 1):
        sample_id = sample["sample_id"]
        if sample_id in finished:
            if sample_index % 100 == 0:
                print(f"[{sample_index:04d}/{len(samples):04d}] SKIP")
            continue
        try:
            messages, has_audio = build_messages(sample)
            audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
            text = processor.apply_chat_template(
                [messages], tokenize=False, add_generation_prompt=True,
            )
            inputs = processor(
                text=text, audio=audios, images=images, videos=videos,
                return_tensors="pt", padding=True, use_audio_in_video=False,
            )
            inputs = inputs.to(model.device).to(model.dtype)
            with torch.inference_mode():
                output_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            generated_ids = output_ids[0, inputs.input_ids.shape[1]:]
            raw_output = processor.decode(generated_ids, skip_special_tokens=True).strip()
            if sample["task_format"] == "mdpe_yes_no":
                prediction = extract_yes_no(raw_output)
                prediction_set = None
            else:
                prediction_set = extract_option_set(raw_output)
                prediction = ",".join(prediction_set) if prediction_set else None
            result = {
                "id": sample_id,
                "dataset": sample["dataset"],
                "condition": args.condition,
                "prediction": prediction,
                "prediction_set": prediction_set,
                "task_format": sample["task_format"],
                "raw_output": raw_output,
                "has_audio": has_audio,
                "graph_sha256": sample["graph_sha256"] if args.condition in {"graph_lora", "graph_sft_shuffled_graph"} else None,
                "protocol": {
                    "model_class": "Qwen2_5OmniThinkerForConditionalGeneration",
                    "model_path": str(args.model_path),
                    "adapter_path": str(adapter_path) if adapter_path else None,
                    "video_fps": VIDEO_FPS,
                    "video_min_pixels": VIDEO_MIN_PIXELS,
                    "video_max_pixels": VIDEO_MAX_PIXELS,
                    "max_new_tokens": args.max_new_tokens,
                    "use_audio_in_video": False,
                    "graph_supplied": args.condition in {"graph_lora", "graph_sft_shuffled_graph"},
                    "excluded_sample_ids": sorted(EXCLUDED_SAMPLE_IDS),
                    "gt_available_to_inference": False,
                },
            }
            results.append(result)
            finished.add(sample_id)
            atomic_save_json(output_path, results)
            parsed = prediction is not None
            print(
                f"[{sample_index:04d}/{len(samples):04d}] {sample_id} | "
                f"parsed={'YES' if parsed else 'NO'} | audio={'YES' if has_audio else 'NO'}"
            )
            del messages, audios, images, videos, inputs, output_ids, generated_ids
            gc.collect()
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as exc:
            gc.collect()
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA OOM at {sample_id}. Saved {len(results)} results; rerun the same command to resume."
            ) from exc

    result_ids = [row["id"] for row in results]
    if len(result_ids) != len(samples) or set(result_ids) != expected_id_set:
        raise RuntimeError("Final result IDs do not exactly match the requested inference IDs")
    parsed_count = sum(row.get("prediction") is not None for row in results)
    summary = {
        "status": "PASS",
        "condition": args.condition,
        "samples": len(results),
        "parsed_answers": parsed_count,
        "unparsed_answers": len(results) - parsed_count,
        "dataset_counts": dict(Counter(row["dataset"] for row in results)),
        "task_format_counts": dict(Counter(row["task_format"] for row in results)),
        "manifest_sha256": file_sha256(args.manifest),
        "s19_audit_sha256": file_sha256(Path(args.graph_root) / "s19_exclusion_aware_audit.json"),
        "prediction_file_sha256": file_sha256(output_path),
        "ground_truth_used": False,
        "accuracy_scored": False,
    }
    summary_path = output_path.with_name(output_path.stem + "_summary.json")
    atomic_save_json(summary_path, summary)
    print("=" * 100)
    print("S20 CONDITION FINISHED")
    print("Condition:", args.condition)
    print("Results:", len(results))
    print("Parsed answers:", parsed_count)
    print("Unparsed answers:", len(results) - parsed_count)
    print("Output:", output_path)
    print("GT used: NO")
    print("Accuracy scored: NO")
    print("[PASS] Matched inference completed.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True, choices=sorted(VALID_CONDITIONS))
    parser.add_argument("--model_path", type=Path, default=MODEL_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--graph_root", type=Path, default=GRAPH_ROOT)
    parser.add_argument("--task_adapter", type=Path, default=TASK_ADAPTER)
    parser.add_argument("--graph_adapter", type=Path, default=GRAPH_ADAPTER)
    parser.add_argument("--output_root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--output_path", type=Path, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--max_samples", type=int, default=None, help="Engineering smoke only; never score.")
    parser.add_argument(
        "--smoke_all_formats", action="store_true",
        help="Engineering smoke: one SocialIQ, one EMER and one MDPE sample.",
    )
    parser.add_argument("--preflight_only", action="store_true")
    args = parser.parse_args()
    if args.max_samples is not None and args.smoke_all_formats:
        parser.error("Use either --max_samples or --smoke_all_formats, not both.")
    if args.preflight_only and (args.max_samples is not None or args.smoke_all_formats):
        parser.error("Preflight must validate the complete 2,688-sample set.")
    return args


if __name__ == "__main__":
    main(parse_args())
