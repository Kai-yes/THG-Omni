import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

ROOT = _thg.ROOT
S20_PATH = ROOT / "scripts/intentbench/S20_run_intentbench_matched_inference.py"

MODEL_PATH = _thg.OMNI
TRAINING_ROOT = (
    ROOT
    / "outputs/training/s31y_task_initialized_joint_graph_lora_v1"
)
FULL_MANIFEST = (
    ROOT
    / "outputs/nextqa/s00_frozen_manifest/nextqa_test_8564.json"
)
SMOKE_MANIFEST = (
    ROOT
    / "outputs/nextqa/s00_frozen_manifest/nextqa_smoke_8types.json"
)
GRAPH_ROOT = ROOT / "outputs/nextqa/s06_predicted_graph_test_8564"
GRAPH_PROTOCOL = GRAPH_ROOT / "s06_protocol.json"
OUTPUT_ROOT = ROOT / "outputs/nextqa/s09_model_comparison_v1"
TASK_ADAPTER_PATH = ROOT / "outputs/training/s31m_step_matched_task_lora_v1/task_lora/adapter"
GRAPH_SFT_ADAPTER_PATH = ROOT / "outputs/training/s31l_positive_graph_sft_lora_v1/best_adapter_epoch_01"
MAX_GRAPH_CHARACTERS = 12000

VIDEO_FPS = 0.25
VIDEO_MIN_PIXELS = 28 * 28
VIDEO_MAX_PIXELS = 196 * 196
DEFAULT_MAX_NEW_TOKENS = 32

EXPECTED_TYPE_COUNTS = Counter({
    "CH": 1173,
    "CW": 3329,
    "DC": 322,
    "DL": 483,
    "DO": 600,
    "TC": 1165,
    "TN": 1399,
    "TP": 93,
})

SYSTEM_PROMPT = """
You are a video understanding assistant.

Analyze the provided video, available audio, question and options carefully.
If auxiliary structured visual evidence is supplied, treat it as uncertain
supporting evidence. Prefer original video and audio when evidence conflicts.

Select exactly one correct option.
Return only one option letter from A to E.
Do not provide explanations.
""".strip()


def import_s20():
    spec = importlib.util.spec_from_file_location(
        "nextqa_frozen_s20",
        S20_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def prepare_samples(manifest_path):
    rows = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    if not isinstance(rows, list):
        raise RuntimeError("NExT-QA manifest must be a JSON list")

    forbidden = {
        "answer",
        "answer_index",
        "answer_letter",
        "answer_text",
        "final_answer",
        "solution",
        "prediction",
        "correctness",
    }

    samples = []
    seen = set()

    for row in rows:
        bad = sorted(set(row) & forbidden)
        if bad:
            raise RuntimeError(
                f"Forbidden inference fields in "
                f"{row.get('sample_id')}: {bad}"
            )

        sample_id = str(row["sample_id"])
        if sample_id in seen:
            raise RuntimeError(f"Duplicate sample ID: {sample_id}")
        seen.add(sample_id)

        video_path = Path(row["video_path"])
        if not video_path.is_file():
            raise FileNotFoundError(video_path)

        options = row.get("options")
        if not isinstance(options, list) or len(options) != 5:
            raise RuntimeError(
                f"{sample_id} does not contain five options"
            )

        subtype = str(row["question_type"])
        if subtype not in EXPECTED_TYPE_COUNTS:
            raise RuntimeError(
                f"Unknown NExT-QA type: {subtype}"
            )

        samples.append({
            "sample_id": sample_id,
            "dataset": "NExT-QA",
            "video_id": str(row["video_id"]),
            "video_path": str(video_path.resolve()),
            "question_id": str(row["question_id"]),
            "question": str(row["question"]).strip(),
            "options": [str(x).strip() for x in options],
            "question_type": subtype,
            "task_group": str(row["task_group"]),
        })

    if manifest_path.resolve() == FULL_MANIFEST.resolve():
        counts = Counter(x["question_type"] for x in samples)
        if len(samples) != 8564:
            raise RuntimeError(
                f"Expected 8564 test questions, got {len(samples)}"
            )
        if counts != EXPECTED_TYPE_COUNTS:
            raise RuntimeError(
                f"Unexpected type distribution: {dict(counts)}"
            )

    return samples


def load_matched_graphs(samples):
    graph_dir = GRAPH_ROOT / "graphs"
    if not graph_dir.is_dir():
        raise FileNotFoundError(graph_dir)
    if not GRAPH_PROTOCOL.is_file():
        raise FileNotFoundError(GRAPH_PROTOCOL)

    expected_ids = {
        sample["sample_id"]
        for sample in samples
    }
    paths = {
        path.stem: path
        for path in graph_dir.glob("*.json")
    }

    if set(paths) != expected_ids:
        missing = sorted(expected_ids - set(paths))
        extra = sorted(set(paths) - expected_ids)
        raise RuntimeError(
            f"Graph/sample mismatch: "
            f"missing={missing}, extra={extra}"
        )

    graphs = {}
    for sample_id in sorted(expected_ids):
        path = paths[sample_id]
        row = json.loads(path.read_text(encoding="utf-8"))

        if str(row.get("sample_id")) != sample_id:
            raise RuntimeError(
                f"Graph sample ID mismatch: {path}"
            )

        text = str(
            row.get("structured_evidence_text") or ""
        ).strip()
        if not text:
            raise RuntimeError(
                f"Empty structured evidence: {path}"
            )
        if len(text) > MAX_GRAPH_CHARACTERS:
            raise RuntimeError(
                f"Graph exceeds character limit: "
                f"{sample_id} / {len(text)}"
            )

        integrity = row.get("scientific_integrity", {})
        for key in (
            "ground_truth_used",
            "benchmark_question_text_used_for_semantics",
            "benchmark_options_used_for_semantics",
            "benchmark_answers_used",
            "historical_predictions_used",
        ):
            if integrity.get(key) is not False:
                raise RuntimeError(
                    f"{sample_id} has invalid integrity "
                    f"flag {key}={integrity.get(key)!r}"
                )

        graph_text = (
            "Auxiliary structured visual evidence:\n"
            + text
        )
        graphs[sample_id] = {
            "path": path,
            "sha256": sha256(path),
            "text": graph_text,
            "characters": len(text),
        }

    return graphs


def build_user_text(s20, sample, graph_text):
    return (
        "Question:\n"
        + sample["question"]
        + "\n\nOptions:\n"
        + s20.format_options(sample["options"])
        + ("\n\n" + graph_text if graph_text else "")
        + "\n\nSelect exactly one correct option. "
        + "Return only one option letter from A to E. "
        + "Do not provide explanations."
    )


def extract_single_choice(s20, raw_output):
    raw_output = str(raw_output or "").strip()
    if not raw_output:
        return None

    tagged = re.findall(
        r"<answer>\s*(.*?)\s*</answer>",
        raw_output,
        flags=re.I | re.S,
    )
    answer_text = tagged[-1].strip() if tagged else raw_output

    parsed = s20.extract_option_set(answer_text)
    if parsed is not None and len(parsed) == 1:
        return parsed[0]

    first = re.match(
        r"^\s*(?:answer\s*[:\-]?\s*)?([A-E])"
        r"(?:\s*[\.\):\-]|\s*$)",
        answer_text,
        flags=re.I,
    )
    if first:
        return first.group(1).upper()

    return None


def resolve_final_adapters(training_root, model_path):
    summary_path = training_root / "summary.json"
    provenance_path = (
        training_root / "task_initialization_provenance.json"
    )

    for path in (summary_path, provenance_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )
    provenance = json.loads(
        provenance_path.read_text(encoding="utf-8")
    )

    if summary.get("status") != "PASS":
        raise RuntimeError("S31Y training status is not PASS")

    if provenance.get(
        "joint_adapter_is_delta_on_merged_task_model"
    ) is not True:
        raise RuntimeError(
            "S31Y adapter is not recorded as a delta "
            "on the merged task model"
        )

    if (
        Path(provenance["base_model"]).resolve()
        != model_path.resolve()
    ):
        raise RuntimeError(
            "Inference base model differs from S31Y training"
        )

    task_adapter = Path(provenance["task_adapter"])
    joint_adapter = Path(summary["best_adapter"])

    for directory in (task_adapter, joint_adapter):
        for filename in (
            "adapter_config.json",
            "adapter_model.safetensors",
        ):
            path = directory / filename
            if not path.is_file():
                raise FileNotFoundError(path)

    if (
        sha256(task_adapter / "adapter_config.json")
        != provenance["task_adapter_config_sha256"]
    ):
        raise RuntimeError(
            "Task adapter configuration changed after S31Y"
        )

    if (
        sha256(task_adapter / "adapter_model.safetensors")
        != provenance["task_adapter_weights_sha256"]
    ):
        raise RuntimeError(
            "Task adapter weights changed after S31Y"
        )

    return task_adapter, joint_adapter


def load_model(condition, model_path, adapter_path):
    import torch
    from peft import PeftModel
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration

    base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        local_files_only=True,
    )
    if condition == "backbone":
        model = base
    else:
        model = PeftModel.from_pretrained(
            base, str(adapter_path), is_trainable=False
        )
    model = model.to("cuda:0").eval()
    print(f"Model loaded on cuda:0: {condition}", flush=True)
    return model



def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=(
            "backbone", "task_lora_no_graph", "task_lora_matched_graph",
            "graph_sft_no_graph", "graph_sft_matched_graph",
        ),
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=MODEL_PATH,
    )
    parser.add_argument(
        "--training_root",
        type=Path,
        default=TRAINING_ROOT,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=FULL_MANIFEST,
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=OUTPUT_ROOT,
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
    )
    parser.add_argument(
        "--preflight_only",
        action="store_true",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    s20 = import_s20()

    if args.smoke:
        raise RuntimeError("Formal S09 is full-8564 only; do not use --smoke")

    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    if not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)

    if args.manifest.resolve() != FULL_MANIFEST.resolve():
        raise RuntimeError("S07 paired formal requires frozen full 8564 manifest")
    samples = prepare_samples(args.manifest)
    use_graph = args.condition.endswith("_matched_graph")
    matched_graphs = load_matched_graphs(samples) if use_graph else {}

    if args.condition == "backbone":
        adapter_path = None
        load_order = "base"
    elif args.condition.startswith("task_lora_"):
        adapter_path = TASK_ADAPTER_PATH
        load_order = "base -> S31M Task-LoRA"
    elif args.condition.startswith("graph_sft_"):
        adapter_path = GRAPH_SFT_ADAPTER_PATH
        load_order = "base -> S31L Graph-SFT"
    else:
        raise RuntimeError(f"Unknown condition: {args.condition}")

    if adapter_path is not None:
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            if not (adapter_path / filename).is_file():
                raise FileNotFoundError(adapter_path / filename)

    suffix = "test_8564"
    output_path = (
        args.output_root
        / args.condition
        / f"nextqa_{args.condition}_{suffix}.json"
    )
    protocol_path = output_path.with_name(
        output_path.stem + "_protocol.json"
    )

    run_protocol = {
        "schema_version": "nextqa_s09_model_comparison_v1",
        "condition": args.condition,
        "dataset": "NExT-QA",
        "split": "test",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "num_samples": len(samples),
        "base_model": str(args.model_path.resolve()),
        "model_load_order": load_order,
        "adapter": str(adapter_path.resolve()) if adapter_path else None,
        "video_fps": VIDEO_FPS,
        "video_min_pixels": VIDEO_MIN_PIXELS,
        "video_max_pixels": VIDEO_MAX_PIXELS,
        "max_new_tokens": args.max_new_tokens,
        "use_audio_in_video": False,
        "separate_audio_input_when_available": True,
        "audio_preprocessing": "ffmpeg_pcm_s16le_16000hz_mono",
        "audio_cache": "outputs/nextqa/s00_audio_cache_16k_mono",
        "videos_with_cached_audio": 993,
        "videos_without_audio_stream": 7,
        "graph_supplied": use_graph,
        "graph_condition": "matched_graph" if use_graph else "none",
        "graph_input_field": "structured_evidence_text" if use_graph else None,
        "graph_root": str(GRAPH_ROOT.resolve()) if use_graph else None,
        "graph_protocol": str(GRAPH_PROTOCOL.resolve()) if use_graph else None,
        "graph_protocol_sha256": sha256(GRAPH_PROTOCOL) if use_graph else None,
        "maximum_graph_characters": MAX_GRAPH_CHARACTERS,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "paired_prompt_version": "nextqa_s07_common_prompt_v2",
        "ground_truth_used_for_inference": False,
        "historical_predictions_used_for_inference": False,
        "answer_format": "one letter from A to E",
        "inference_device": "cuda:0",
    }


    run_protocol.update({
        "adapter_config_sha256": (
            sha256(adapter_path / "adapter_config.json") if adapter_path else None
        ),
        "adapter_weights_sha256": (
            sha256(adapter_path / "adapter_model.safetensors") if adapter_path else None
        ),
        "generation_eos_token_id": 151645,
        "generation_pad_token_id": 151643,
        "generation_do_sample": False,
    })

    print(
        "Manifest:",
        args.manifest,
        run_protocol["manifest_sha256"],
        flush=True,
    )
    print(
        "Samples:",
        len(samples),
        dict(Counter(x["question_type"] for x in samples)),
        flush=True,
    )
    print("GT read during inference: NO", flush=True)
    print("Graph supplied:", "YES (matched)" if use_graph else "NO", flush=True)

    if args.preflight_only:
        print(json.dumps(
            run_protocol,
            ensure_ascii=False,
            indent=2,
        ))
        print("PREFLIGHT: PASS")
        return

    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen2_5OmniProcessor

    if protocol_path.exists():
        existing_protocol = json.loads(
            protocol_path.read_text(encoding="utf-8")
        )
        if existing_protocol != run_protocol:
            raise RuntimeError(
                "Existing protocol differs; refusing resume"
            )
    else:
        atomic_json(protocol_path, run_protocol)

    results = (
        json.loads(output_path.read_text(encoding="utf-8"))
        if output_path.exists()
        else []
    )

    wanted = {sample["sample_id"] for sample in samples}
    finished = set()

    for result in results:
        sample_id = result.get("sample_id")
        if (
            sample_id not in wanted
            or sample_id in finished
            or result.get("condition") != args.condition
        ):
            raise RuntimeError(
                f"Invalid resume record: {sample_id}"
            )
        finished.add(sample_id)

    print(
        f"Resuming: {len(finished)} / {len(samples)}",
        flush=True,
    )

    if len(finished) == len(samples):
        print("Already complete:", output_path)
        return

    processor = Qwen2_5OmniProcessor.from_pretrained(
        str(args.model_path),
        local_files_only=True,
    )
    model = load_model(args.condition, args.model_path, adapter_path)

    parameter_devices = {
        str(parameter.device)
        for parameter in model.parameters()
    }
    print("Model parameter devices:", sorted(parameter_devices), flush=True)

    if not parameter_devices:
        raise RuntimeError("Model has no parameters")
    if any(not device.startswith("cuda:") for device in parameter_devices):
        raise RuntimeError(
            f"Model is not fully on GPU: {sorted(parameter_devices)}"
        )

    allocated_gib = torch.cuda.memory_allocated(0) / (1024 ** 3)
    print(
        f"CUDA memory allocated: {allocated_gib:.2f} GiB",
        flush=True,
    )

    for position, sample in enumerate(samples, 1):
        if sample["sample_id"] in finished:
            continue

        print(
            f"[{position:04d}/{len(samples):04d}] "
            f"START {sample['sample_id']} "
            f"type={sample['question_type']}",
            flush=True,
        )

        graph = matched_graphs[sample["sample_id"]] if use_graph else None
        graph_text = graph["text"] if use_graph else ""
        video_path = Path(sample["video_path"])
        source_has_audio = s20.check_video_has_audio(video_path)
        audio_path = (
            ROOT
            / "outputs/nextqa/s00_audio_cache_16k_mono"
            / f"{video_path.stem}.wav"
        )
        has_audio = audio_path.is_file()

        if source_has_audio and not has_audio:
            raise RuntimeError(
                "Source video contains audio but its WAV cache is missing: "
                f"{video_path}"
            )

        if has_audio and audio_path.stat().st_size <= 44:
            raise RuntimeError(
                f"Invalid cached WAV file: {audio_path}"
            )

        content = [{
            "type": "video",
            "video": str(video_path),
            "fps": VIDEO_FPS,
            "min_pixels": VIDEO_MIN_PIXELS,
            "max_pixels": VIDEO_MAX_PIXELS,
        }]

        if has_audio:
            content.append({
                "type": "audio",
                "audio": str(audio_path),
            })

        content.append({
            "type": "text",
            "text": build_user_text(s20, sample, graph_text),
        })

        messages = [
            {
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                }],
            },
            {
                "role": "user",
                "content": content,
            },
        ]

        try:
            audios, images, videos = process_mm_info(
                messages,
                use_audio_in_video=False,
            )

            chat_text = processor.apply_chat_template(
                [messages],
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = processor(
                text=chat_text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            )

            inputs = inputs.to("cuda:0").to(model.dtype)

            print(
                f"[{position:04d}/{len(samples):04d}] "
                f"GENERATING on cuda:0 "
                f"audio={has_audio}",
                flush=True,
            )

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=151645,
                    pad_token_id=151643,
                    do_sample=False,
                )

            generated_ids = output_ids[
                0,
                inputs.input_ids.shape[1]:,
            ]
            raw_output = processor.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()

        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"OOM at {sample['sample_id']}; "
                f"{len(results)} rows already saved"
            ) from exc

        prediction = extract_single_choice(
            s20,
            raw_output,
        )

        results.append({
            "sample_id": sample["sample_id"],
            "dataset": "NExT-QA",
            "split": "test",
            "video_id": sample["video_id"],
            "question_id": sample["question_id"],
            "question_type": sample["question_type"],
            "task_group": sample["task_group"],
            "condition": args.condition,
            "graph_path": str(graph["path"].resolve()) if use_graph else None,
            "graph_sha256": graph["sha256"] if use_graph else None,
            "graph_characters": graph["characters"] if use_graph else 0,
            "prediction": prediction,
            "raw_output": raw_output,
            "has_audio": has_audio,
            "source_video_has_audio": source_has_audio,
            "protocol": {
                "video_fps": VIDEO_FPS,
                "video_min_pixels": VIDEO_MIN_PIXELS,
                "video_max_pixels": VIDEO_MAX_PIXELS,
                "use_audio_in_video": False,
                "separate_audio_input": has_audio,
                "audio_preprocessing": (
                    "ffmpeg_pcm_s16le_16000hz_mono"
                    if has_audio else None
                ),
                "audio_source": (
                    str(audio_path.resolve())
                    if has_audio else None
                ),
                "max_new_tokens": args.max_new_tokens,
                "graph_supplied": use_graph,
                "graph_condition": "matched_graph" if use_graph else "none",
                "graph_input_field": "structured_evidence_text" if use_graph else None,
                "ground_truth_used": False,
            },
        })

        atomic_json(output_path, results)
        finished.add(sample["sample_id"])

        print(
            f"[{position:04d}/{len(samples):04d}] "
            f"DONE parsed={prediction is not None} "
            f"raw={raw_output[:100]!r}",
            flush=True,
        )

        del (
            messages,
            audios,
            images,
            videos,
            inputs,
            output_ids,
            generated_ids,
        )
        gc.collect()
        torch.cuda.empty_cache()

    result_ids = [row["sample_id"] for row in results]
    if (
        len(result_ids) != len(samples)
        or len(set(result_ids)) != len(samples)
        or set(result_ids) != wanted
    ):
        raise RuntimeError("Incomplete or duplicate prediction records")

    parsed = sum(row.get("prediction") is not None for row in results)
    print("COMPLETE:", output_path)
    print("Parsed:", parsed, "/", len(results))
    print("Prediction SHA256:", sha256(output_path))
    print("FINAL_AUDIT: PASS")


if __name__ == "__main__":
    main()
