#!/usr/bin/env python3
"""Inference-only HumanOmniV2 baseline on the frozen IntentBench S18 split.

Loads no answers, graphs, scene-graph annotations or verification outputs.
Run from the experiment project's root, with --s20 pointing to the original
S20_run_intentbench_matched_inference.py script.
"""
import thg_paths as _thg

import argparse
import gc
import importlib.util
import json
from collections import Counter
from pathlib import Path

def s20_module(path):
    spec = importlib.util.spec_from_file_location("frozen_s20", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def prepare(mod, manifest):
    data = mod.load_json(manifest)
    mod.assert_no_forbidden_fields(data)
    rows = mod.extract_rows(data)
    if len(rows) != 2689:
        raise RuntimeError(f"S18 manifest must contain 2689 rows, got {len(rows)}")
    out = []
    seen = set()
    for row in rows:
        sid = str(mod.first_present(row, ("sample_id", "qid", "id")))
        if sid in seen:
            raise RuntimeError(f"Duplicate ID {sid}")
        seen.add(sid)
        if sid in mod.EXCLUDED_SAMPLE_IDS:
            continue
        dataset = str(mod.first_present(row, ("dataset", "source", "subset"), required=False) or "IntentBench")
        options = row.get("options", row.get("choices"))
        problem_type = str(row.get("problem_type") or "")
        if dataset == "MDPE" or problem_type == "judge":
            if options is not None:
                raise RuntimeError(f"Unexpected options on MDPE row {sid}")
            fmt = "mdpe_yes_no"
        else:
            if not isinstance(options, list) or not 2 <= len(options) <= 6:
                raise RuntimeError(f"Invalid options on {sid}")
            fmt = "emer_multilabel" if dataset == "EMER" else "social_single_choice"
        out.append(dict(sample_id=sid, dataset=dataset,
                        problem=str(mod.first_present(row, ("question", "problem", "query"))).strip(),
                        options=options, task_format=fmt,
                        video_path=str(mod.resolve_video_path(row))))
    counts = Counter(r["dataset"] for r in out)
    if len(out) != 2688 or counts != Counter({"Socialiq":2356,"EMER":133,"MDPE":199}):
        raise RuntimeError(f"Incorrect frozen selection: {len(out)}, {dict(counts)}")
    return out

def prompt(mod, row):
    if row["task_format"] == "mdpe_yes_no":
        return ("Question:\n" + row["problem"] + "\n\n"
                "Determine whether the person is lying while answering the stated question. "
                "Return only Yes or No. Do not provide explanations.")
    return ("Question:\n" + row["problem"] + "\n\nOptions:\n"
            + mod.format_options(row["options"]) + "\n\n"
            "Select all correct options. Return only the selected option letter or letters "
            "from A to F. If multiple options are correct, separate them with commas. "
            "Do not provide explanations.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--s20", type=Path, default=Path("scripts/intentbench/S20_run_intentbench_matched_inference.py"))
    p.add_argument("--manifest", type=Path, default=Path("outputs/intentbench/s18_frozen_manifest/intentbench_s18_inference_safe_2689.json"))
    p.add_argument("--model", type=Path, default=_thg.HUMAN)
    p.add_argument("--output", type=Path, default=Path("outputs/intentbench/humanomniv2_baseline/humanomniv2_2688.json"))
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--preflight_only", action="store_true")
    p.add_argument("--smoke_all_formats", action="store_true")
    args = p.parse_args()
    mod = s20_module(args.s20.resolve())
    samples = prepare(mod, args.manifest)
    print("frozen manifest:", args.manifest, mod.file_sha256(args.manifest), flush=True)
    print("selected:", len(samples), dict(Counter(x["dataset"] for x in samples)), flush=True)
    print("GT and scene graph read: NO", flush=True)
    if args.preflight_only:
        return
    if args.smoke_all_formats:
        formats = ("social_single_choice", "emer_multilabel", "mdpe_yes_no")
        samples = [next(x for x in samples if x["task_format"] == fmt) for fmt in formats]
        args.output = args.output.with_name("humanomniv2_smoke_3.json")
    if not args.model.is_dir():
        raise FileNotFoundError(f"HumanOmniV2 weights not found: {args.model}")

    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    from qwen_omni_utils import process_mm_info
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = mod.load_json(args.output) if args.output.exists() else []
    wanted = {x["sample_id"] for x in samples}
    finished = set()
    for r in results:
        sid = r["id"]
        if sid not in wanted or sid in finished or r.get("condition") != "humanomniv2_no_graph":
            raise RuntimeError(f"Invalid resume entry: {sid}")
        finished.add(sid)
    print("resuming:", len(finished), "of", len(samples), flush=True)
    if len(finished) == len(samples):
        print("already complete", flush=True)
        return
    processor = Qwen2_5OmniProcessor.from_pretrained(str(args.model), local_files_only=True)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(args.model), torch_dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", local_files_only=True).to("cuda:0").eval()
    for n, row in enumerate(samples, 1):
        if row["sample_id"] in finished:
            continue
        print(f"[{n}/{len(samples)}] START {row["sample_id"]}", flush=True)
        video = Path(row["video_path"])
        use_audio = mod.check_video_has_audio(video)
        content = [{"type":"video", "video":str(video), "fps":0.25,
                    "min_pixels":28*28, "max_pixels":196*196}]
        if use_audio:
            content.append({"type":"audio", "audio":str(video)})
        content.append({"type":"text", "text":prompt(mod,row)})
        system = ("You are a video understanding assistant. Analyze the provided video, "
                  "audio, question, and options carefully. Return only the selected option "
                  "letter or letters from A to F; for multiple options, separate letters "
                  "with commas. Do not provide explanations.")
        if row["task_format"] == "mdpe_yes_no":
            system = ("You are a video understanding assistant. Analyze the video, audio, "
                      "and question. Determine whether the person is lying while answering "
                      "the stated question. Return only Yes or No. Do not provide explanations.")
        messages = [{"role":"system", "content":[{"type":"text", "text":system}]},
                    {"role":"user", "content":content}]
        try:
            audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
            chat = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
            inputs = processor(text=chat, audio=audios, images=images, videos=videos,
                               return_tensors="pt", padding=True, use_audio_in_video=False)
            inputs = inputs.to(model.device).to(model.dtype)
            print(f"[{n}/{len(samples)}] GENERATING {row["sample_id"]} on {model.device}", flush=True)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            tokens = generated[0, inputs.input_ids.shape[1]:]
            raw = processor.decode(tokens, skip_special_tokens=True).strip()
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise RuntimeError(f"OOM at {row['sample_id']}; {len(results)} rows saved; rerun to resume") from e
        import re
        answers = re.findall(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.I | re.S)
        answer_text = answers[-1].strip() if answers else raw
        pred_set = None if row["task_format"] == "mdpe_yes_no" else mod.extract_option_set(answer_text)
        prediction = mod.extract_yes_no(answer_text) if row["task_format"] == "mdpe_yes_no" else ",".join(pred_set) if pred_set else None
        results.append(dict(id=row["sample_id"], dataset=row["dataset"],
                            task_format=row["task_format"], condition="humanomniv2_no_graph",
                            prediction=prediction, prediction_set=pred_set,
                            raw_output=raw, has_audio=use_audio,
                            protocol=dict(model=str(args.model), video_fps=0.25,
                                          video_min_pixels=28*28, video_max_pixels=196*196,
                                          use_audio_in_video=False, max_new_tokens=args.max_new_tokens,
                                          graph_supplied=False, ground_truth_used=False)))
        mod.atomic_save_json(args.output, results)
        finished.add(row["sample_id"])
        print(f"[{n:04d}/{len(samples):04d}] {row['sample_id']} parsed={prediction is not None} audio={use_audio}", flush=True)
        del inputs, generated, tokens, audios, images, videos
        gc.collect()
        torch.cuda.empty_cache()
    ids = [r["id"] for r in results]
    if len(ids) != len(samples) or set(ids) != wanted:
        raise RuntimeError("Incomplete or duplicate result IDs")
    print("COMPLETE", args.output, "parsed", sum(r["prediction"] is not None for r in results), flush=True)

if __name__ == "__main__":
    main()
