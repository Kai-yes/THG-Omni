#!/usr/bin/env python3
"""Video-only Vicuna-based LLaVA-NeXT-Video baseline on the frozen S18 split.

GT and graphs are never loaded. Requires the separate
run_humanomniv2_intentbench.py file for common frozen-manifest preparation.
"""
import thg_paths as _thg

import argparse
import gc
import json
import math
import re
from pathlib import Path

import av
import numpy as np

from run_humanomniv2_intentbench import prepare, s20_module


def load_frames(path, count=8):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        total = stream.frames
        if not total:
            duration = float(stream.duration * stream.time_base) if stream.duration else float(container.duration / av.time_base)
            total = max(1, math.ceil(duration * float(stream.average_rate)))
        indices = np.linspace(0, max(0, total - 1), count).round().astype(int)
        selected = set(map(int, indices))
        frames = []
        for index, frame in enumerate(container.decode(video=0)):
            if index in selected:
                frames.append(frame.to_ndarray(format="rgb24"))
            if index >= indices[-1]:
                break
        if not frames:
            raise RuntimeError(f"No decodable video frames: {path}")
        while len(frames) < count:
            frames.append(frames[-1])
        return np.stack(frames[:count])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--s20", type=Path, default=Path("scripts/intentbench/S20_run_intentbench_matched_inference.py"))
    p.add_argument("--manifest", type=Path, default=Path("outputs/intentbench/s18_frozen_manifest/intentbench_s18_inference_safe_2689.json"))
    p.add_argument("--model", type=Path, default=_thg.LLAVA)
    p.add_argument("--output", type=Path, default=Path("outputs/intentbench/llava_next_video_baseline/llava_next_video_2688.json"))
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--preflight_only", action="store_true")
    p.add_argument("--smoke_all_formats", action="store_true")
    args = p.parse_args()
    if args.frames < 1:
        p.error("--frames must be positive")
    mod = s20_module(args.s20.resolve())
    samples = prepare(mod, args.manifest)
    print("Frozen manifest:", mod.file_sha256(args.manifest), flush=True)
    print("Samples:", len(samples), "GT/graph/audio supplied: NO", flush=True)
    if args.preflight_only:
        return
    if args.smoke_all_formats:
        samples = [next(x for x in samples if x["task_format"] == fmt) for fmt in
                   ("social_single_choice", "emer_multilabel", "mdpe_yes_no")]
        args.output = args.output.with_name("llava_next_video_smoke_3.json")
    if not (args.model / "config.json").is_file():
        raise FileNotFoundError(f"Model not fully downloaded at {args.model}")

    import torch
    from transformers import LlavaNextVideoProcessor, LlavaNextVideoForConditionalGeneration
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = mod.load_json(args.output) if args.output.exists() else []
    wanted = {x["sample_id"] for x in samples}
    completed = set()
    for row in rows:
        sid = row["id"]
        if sid not in wanted or sid in completed or row.get("condition") != "llava_next_video_video_only":
            raise RuntimeError(f"Invalid resume record: {sid}")
        completed.add(sid)
    print("Resuming", len(completed), "/", len(samples), flush=True)
    if len(completed) == len(samples):
        return
    processor = LlavaNextVideoProcessor.from_pretrained(str(args.model), local_files_only=True)
    model = LlavaNextVideoForConditionalGeneration.from_pretrained(
        str(args.model), torch_dtype=torch.float16, low_cpu_mem_usage=True,
        local_files_only=True, attn_implementation="sdpa").to("cuda:0").eval()
    print("Model device:", model.device, flush=True)
    for n, sample in enumerate(samples, 1):
        if sample["sample_id"] in completed:
            continue
        print(f"[{n:04d}/{len(samples):04d}] START {sample['sample_id']}", flush=True)
        options = ("\nOptions:\n" + mod.format_options(sample["options"])) if sample["options"] else ""
        if sample["task_format"] == "mdpe_yes_no":
            query = ("Question:\n" + sample["problem"] + "\n"
                     "Is the person lying while answering the stated question? "
                     "Reply with exactly one word: Yes or No.")
        else:
            query = ("Question:\n" + sample["problem"] + options + "\n"
                     "Select all correct options. Answer only the letter or letters A to F, "
                     "separated by commas. No explanation.")
        conversation = [{"role":"user", "content":[{"type":"text", "text":query}, {"type":"video"}]}]
        prompt = f"[INST] {query}\n{processor.video_token} [/INST]"
        frames = load_frames(sample["video_path"], args.frames)
        inputs = processor(text=prompt, videos=frames, padding=True, return_tensors="pt")
        inputs = inputs.to(model.device)
        print(f"[{n:04d}/{len(samples):04d}] GENERATING {sample['sample_id']} on {model.device}", flush=True)
        try:
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            raise RuntimeError(f"OOM at {sample['sample_id']}; saved {len(rows)}; resume after fixing") from error
        raw = processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        answers = re.findall(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.I | re.S)
        answer_text = answers[-1].strip() if answers else raw
        pred_set = None if sample["task_format"] == "mdpe_yes_no" else mod.extract_option_set(answer_text)
        if sample["task_format"] == "mdpe_yes_no":
            first_word = re.match(r"^\s*(Yes|No)\b", answer_text, flags=re.I)
            prediction = first_word.group(1).capitalize() if first_word else mod.extract_yes_no(answer_text)
        else:
            prediction = ",".join(pred_set) if pred_set else None
        rows.append(dict(id=sample["sample_id"], dataset=sample["dataset"],
                         condition="llava_next_video_video_only", task_format=sample["task_format"],
                         prediction=prediction, prediction_set=pred_set, raw_output=raw,
                         has_audio=False, protocol=dict(model=str(args.model),
                         frames=args.frames, frame_selection="uniform", source_audio=False,
                         graph_supplied=False, ground_truth_used=False,
                         max_new_tokens=args.max_new_tokens)))
        mod.atomic_save_json(args.output, rows)
        completed.add(sample["sample_id"])
        print(f"[{n:04d}/{len(samples):04d}] parsed={prediction is not None} raw={raw[:100]!r}", flush=True)
        del frames, inputs, output
        gc.collect()
        torch.cuda.empty_cache()
    if len(rows) != len(samples) or {r["id"] for r in rows} != wanted:
        raise RuntimeError("Incomplete prediction set")
    print("COMPLETE", args.output, "parsed", sum(r["prediction"] is not None for r in rows), flush=True)


if __name__ == "__main__":
    main()
