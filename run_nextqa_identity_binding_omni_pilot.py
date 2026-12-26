"""Use the previously successful local Omni verifier for the binding pilot.

Requires the unchanged run_nextqa_identity_binding_pilot.py beside this file.
This is a separate, post-hoc model-proposed binding experiment. The original
Qwen3-VL semantic annotations, benchmark graphs and QA predictions are unchanged.
No human review decisions are read. Default is preparation only; --run uses GPU.
"""
from __future__ import annotations

import thg_paths as _thg

import argparse
import json
import os
from pathlib import Path
import sys
import time

import run_nextqa_identity_binding_pilot as binding

VERSION = "native_binding_qwen25omni_pilot_v1"


def choose_model(root, explicit=None):
    candidates = []
    if explicit is not None:
        candidates.append(("command_line", Path(explicit)))
    else:
        for relative in (
            "outputs/intentbench/s31av_auto_identity_correspondence_v1/protocol.json",
            "outputs/nextqa/s24_auto_video_verification_v2/protocol.json",
        ):
            protocol = root / relative
            if protocol.is_file():
                data = json.loads(protocol.read_text(encoding="utf-8"))
                if data.get("adapters_loaded") is not False:
                    continue
                if data.get("model"):
                    candidates.append((str(protocol), Path(data["model"])))
        candidates.append(("previous_identity_verifier_default",
                           _thg.OMNI))
    failures = []
    for source, path in candidates:
        try:
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            if config.get("model_type") != "qwen2_5_omni":
                failures.append(f"{path}: not a Qwen2.5-Omni configuration")
                continue
            index_path = path / "model.safetensors.index.json"
            if index_path.is_file():
                index = json.loads(index_path.read_text(encoding="utf-8"))
                shards = sorted(set(index["weight_map"].values()))
                missing = [s for s in shards if not (path / s).is_file()]
                if not shards or missing:
                    failures.append(f"{path}: missing weight shards {missing}")
                    continue
            elif not (path / "model.safetensors").is_file():
                failures.append(f"{path}: no local safetensors weights/index")
                continue
            return path, source
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures.append(f"{path}: {type(error).__name__}: {error}")
    raise SystemExit("No readable local Omni verifier found at recorded paths:\n"
                     + "\n".join(failures)
                     + "\nNo download, directory-wide search, or CUDA load was attempted.")


def messages_for(packet):
    request = {k: v for k, v in packet.items()
               if k not in {"video_path", "card_images"}}
    content = [dict(type="video", video=packet["video_path"], fps=2.0,
                    min_pixels=28*28, max_pixels=196*196)]
    content.extend(dict(type="image", image=p, max_pixels=1536*28*28)
                   for p in packet["card_images"])
    content.append(dict(type="text", text=json.dumps(request, ensure_ascii=False)))
    return [dict(role="system", content=[dict(type="text", text=binding.SYSTEM)]),
            dict(role="user", content=content)]


def run(args, packets, out, model_source):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or visible == "-1" or "," in visible:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU.")
    existing = [p["sample_id"] for p, _, folder in packets
                if (folder / "binding_result.json").exists()]
    if existing:
        raise SystemExit("Existing results retained: " + ", ".join(existing)
                         + ". Select pending cases with --case, or use a new --output-root.")
    sys.path.insert(0, str(args.project_root))
    print("Loading the same unadapted local backbone as the previous verifier...", flush=True)
    import torch
    from transformers import Qwen2_5OmniProcessor
    from qwen_omni_utils import process_mm_info
    import run_thg_nextqa_identity_temporal as base
    if not torch.cuda.is_available():
        raise RuntimeError("No visible CUDA GPU")
    free, _ = torch.cuda.mem_get_info(0)
    print(f"Visible GPU free: {free/2**30:.2f} GiB (informational only)", flush=True)
    processor = Qwen2_5OmniProcessor.from_pretrained(
        str(args.model_path), local_files_only=True)
    model = base.load_model("backbone", args.model_path, None, None)
    print("MODEL LOADED: Qwen2.5-Omni; no LoRA adapter", flush=True)
    summaries = []
    for number, (packet, claims, folder) in enumerate(packets, 1):
        started = time.monotonic()
        info = dict(version=VERSION, model_path=str(args.model_path),
                    model_path_record_source=model_source,
                    model_config_sha256=binding.sha(args.model_path / "config.json"),
                    runner_sha256=binding.sha(Path(__file__)),
                    binding_helper_sha256=binding.sha(Path(binding.__file__)),
                    adapters_loaded=False, video_fps=2.0,
                    video_max_pixels=196*196, image_max_pixels=1536*28*28,
                    max_new_tokens=args.max_new_tokens, do_sample=False,
                    audio_used=False, human_review_labels_used=False,
                    source_claims_regenerated=False,
                    benchmark_questions_or_answers_used=False)
        binding.write_json(folder / "inference_info.json", info, immutable=True)
        print(f"[{number}/{len(packets)}] START {packet['sample_id']}: decoding video and cards", flush=True)
        messages = messages_for(packet)
        audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
        chat = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        inputs = processor(text=chat, audio=audios, images=images, videos=videos,
                           return_tensors="pt", padding=True, use_audio_in_video=False)
        inputs = inputs.to("cuda:0").to(model.dtype)
        input_tokens = int(inputs.input_ids.shape[1])
        print(f"GENERATING: {input_tokens} input tokens", flush=True)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                       do_sample=False, eos_token_id=151645,
                                       pad_token_id=151643)
        count = int(generated.shape[1] - input_tokens)
        raw = processor.decode(generated[0, input_tokens:], skip_special_tokens=True).strip()
        output = binding.extract_json(raw)
        errors, warnings = binding.validate(output, packet)
        if count >= args.max_new_tokens:
            warnings = sorted(set(warnings + ["output_token_limit_reached"]))
        record = dict(sample_id=packet["sample_id"], version=VERSION,
                      output=output, raw_output=raw, schema_valid=not errors,
                      validation_errors=errors, consistency_warnings=warnings,
                      generated_tokens=count, human_review_labels_used=False,
                      source_claims_regenerated=False,
                      interpretation="Post-hoc model-proposed bindings, not human identity accuracy or official QA inputs.")
        binding.write_json(folder / "binding_result.json", record)
        if not errors:
            binding.write_json(folder / "proposed_binding_graph.json",
                               binding.compile_proposal(output, claims))
        row = dict(sample_id=packet["sample_id"], schema_valid=not errors,
                   validation_errors=errors,
                   elapsed_seconds=round(time.monotonic()-started, 2),
                   unresolved_semantic_references=(len(output["unresolved_semantic_references"])
                                                   if not errors else None))
        summaries.append(row)
        binding.write_json(out / "last_run_summary.json", dict(version=VERSION, results=summaries))
        print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)
        if not errors:
            for person in output["people"]:
                print("BINDING:", json.dumps(dict(person_id=person["person_id"],
                      semantic_aliases=person["semantic_aliases"],
                      geometry_status=person["geometry_status"],
                      track_links=person["track_links"]), ensure_ascii=False), flush=True)
            print("REGION TYPES:", json.dumps({r["track_id"]: r["region_type"]
                  for r in output["track_assessments"]}, ensure_ascii=False), flush=True)
        print("SAVED:", folder / "binding_result.json", flush=True)
        del inputs, generated, audios, images, videos, messages
        torch.cuda.empty_cache()
    if any(not r["schema_valid"] for r in summaries):
        raise SystemExit("Some responses failed schema validation; raw responses were retained.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path,
                   default=_thg.ROOT)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--native-root", type=Path)
    p.add_argument("--graph-root", type=Path)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--case", action="append", choices=binding.CASES)
    p.add_argument("--gpu-inventory", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if args.max_new_tokens < 1:
        p.error("--max-new-tokens must be positive")
    args.model_path, source = choose_model(args.project_root, args.model_path)
    print("MODEL PATH:", args.model_path, flush=True)
    print("PATH SOURCE:", source, flush=True)
    if args.output_root is None:
        args.output_root = args.project_root / "outputs/nextqa/s05_identity_binding_omni_pilot_v1"
    protected = args.project_root / "outputs/nextqa/s05_identity_binding_pilot_v1"
    if args.output_root.resolve() == protected.resolve():
        p.error("Use a separate output folder for the Omni binding experiment.")
    packets, out, exists = binding.prepare(args)
    if not exists:
        raise SystemExit("Model configuration became unavailable during preparation")
    if args.run:
        run(args, packets, out, source)


if __name__ == "__main__":
    main()
