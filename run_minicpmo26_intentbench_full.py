"""Run and score the full MiniCPM-o 2.6 audio-video IntentBench baseline."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

from run_minicpmo26_intentbench_smoke import AUDIO_RATE, FRAME_SIZE, S20_PATH, av_units, save_json


ROOT = Path("outputs/intentbench/minicpmo26_baseline")
DATASET_COUNTS = {"Socialiq": 2356, "EMER": 133, "MDPE": 199}
SECONDS = 86
MIN_FREE_MIB = 24 * 1024
MODEL_NAME = "MiniCPM-o 2.6"


def pilot_rows(rows):
    selected = []
    for dataset in DATASET_COUNTS:
        unique = {}
        for row in rows:
            if row["dataset"] == dataset:
                unique.setdefault(row["video_path"], row)
        videos = sorted(unique.values(), key=lambda row: row["duration_s"])
        selected.extend((videos[len(videos) // 2], videos[-1]))
    return selected


def parse_file(raw_path, parsed_path, pilot):
    spec = importlib.util.spec_from_file_location("intentbench_s20", S20_PATH)
    s20 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = s20
    spec.loader.exec_module(s20)

    rows = json.loads(raw_path.read_text(encoding="utf-8"))
    counts = Counter()
    for row in rows:
        raw = row["raw_output"]
        tagged = re.findall(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.I | re.S)
        answer = tagged[-1].strip() if tagged else raw
        if row["task_format"] == "mdpe_yes_no":
            row["prediction"] = s20.extract_yes_no(answer)
            row["prediction_set"] = None
        else:
            options = s20.extract_option_set(answer)
            if row["task_format"] == "social_single_choice" and options and len(options) != 1:
                options = None
            row["prediction"] = ",".join(options) if options else None
            row["prediction_set"] = options
        if row["prediction"] is not None:
            counts[row["dataset"]] += 1
        if pilot:
            print(f'Pilot {row["id"]}: {row["prediction"]!r}', flush=True)

    save_json(parsed_path, rows)
    total = sum(counts.values())
    print(f"Parsed {total}/{len(rows)} {dict(counts)}", flush=True)
    if pilot and total != len(rows):
        raise RuntimeError(f"Pilot parse failed. Check {parsed_path} before running the full set.")


def question_prompt(row):
    prompt = row["prompt"]
    if row["task_format"] != "social_single_choice":
        return prompt
    question, marker, _ = prompt.rpartition("\n\nSelect all correct options.")
    if not marker:
        raise ValueError(f'Unexpected Social-IQ prompt for {row["sample_id"]}')
    return question + "\n\nChoose exactly one option. Return only its letter. Do not provide explanations."


def run_locked(args):
    manifest_bytes = args.inputs.read_bytes()
    rows = json.loads(manifest_bytes)
    counts = Counter(row["dataset"] for row in rows)
    if counts != DATASET_COUNTS or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected IntentBench selection: {dict(counts)}")
    if any(not row["has_audio"] or not 0 < row["duration_s"] <= SECONDS for row in rows):
        raise ValueError(f"Expected audio and video duration within {SECONDS}s for every row")

    model_path = str(args.model.resolve(strict=True))
    protocol = {
        "model": model_path, "video_fps": 1, "clip_prefix_seconds": SECONDS,
        "frame_size": FRAME_SIZE, "audio_rate": AUDIO_RATE, "dtype": "bfloat16",
        "sampling": False, "num_beams": 1, "max_new_tokens": 32,
        "socialiq_answer_format": "one_option_letter",
        "graph_supplied": False, "ground_truth_used": False,
    }
    signature = json.dumps({
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "protocol": protocol,
    }, sort_keys=True)
    python = str(args.sam3_python.resolve(strict=True))
    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    script = str(Path(__file__).resolve())
    out = args.out_dir

    def parse_rows(name, results, pilot=False):
        raw = out / f"{name}_raw.json"
        parsed = out / f"{name}_predictions.json"
        save_json(raw, results)
        cmd = [python, script, "--parse-raw", str(raw), "--parsed", str(parsed)]
        if pilot:
            cmd.append("--pilot-check")
        subprocess.run(cmd, env=cpu_env, check=True)
        return parsed

    pilot = pilot_rows(rows)
    ordered = sorted(rows, key=lambda row: row["video_path"])

    with closing(sqlite3.connect(out / "full_checkpoint.sqlite3")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (signature TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
            previous = db.execute("SELECT signature FROM metadata").fetchone()
            if previous is None:
                db.execute("INSERT INTO metadata VALUES (?)", (signature,))
            elif previous[0] != signature:
                raise RuntimeError("Manifest or inference protocol changed. Use a different --out-dir.")
        results = {key: json.loads(value) for key, value in db.execute("SELECT id, result FROM predictions")}
        print(f"Checkpoint {len(results)}/{len(rows)}", flush=True)

        if len(results) < len(rows):
            import torch
            from transformers import AutoModel, AutoTokenizer

            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expose exactly one GPU using CUDA_VISIBLE_DEVICES")
            free_mib = torch.cuda.mem_get_info(0)[0] // (1024 * 1024)
            if free_mib < MIN_FREE_MIB:
                raise RuntimeError(f"Only {free_mib} MiB free; need {MIN_FREE_MIB} MiB to start")
            print(f"Loading {model_path} on {torch.cuda.get_device_name(0)} ({free_mib} MiB free)", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True, local_files_only=True
            )
            model = AutoModel.from_pretrained(
                model_path, trust_remote_code=True, local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                low_cpu_mem_usage=True, init_vision=True, init_audio=True, init_tts=False,
            ).eval().to("cuda:0")

            last_video, units = None, None

            def predict(batch):
                nonlocal last_video, units
                for row in batch:
                    sample_id = row["sample_id"]
                    if sample_id in results:
                        continue
                    video = row["video_path"]
                    if video != last_video:
                        units = av_units(video, SECONDS)
                        last_video = video
                    count = len(units) // 3
                    print(f"[{len(results) + 1}/{len(rows)}] {sample_id}: {count} AV units", flush=True)
                    messages = [{"role": "user", "content": [*units, "\n\n" + question_prompt(row)]}]
                    with torch.inference_mode():
                        raw = model.chat(
                            msgs=messages, tokenizer=tokenizer, omni_input=True,
                            generate_audio=False, sampling=False, num_beams=1,
                            max_new_tokens=32, max_slice_nums=1, use_image_id=False,
                        ).strip()
                    record = {
                        "id": sample_id, "dataset": row["dataset"], "task_format": row["task_format"],
                        "condition": "minicpmo26_no_graph", "raw_output": raw, "has_audio": True,
                        "av_units": count, "protocol": protocol,
                    }
                    with db:
                        db.execute("INSERT INTO predictions VALUES (?, ?)", (sample_id, json.dumps(record)))
                    results[sample_id] = record

            predict(pilot)
            parse_rows("fullclip_pilot", [results[row["sample_id"]] for row in pilot], pilot=True)
            print("Full-clip pilot passed. Continuing the full manifest.", flush=True)
            predict(ordered)
            print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            del model

    predictions = parse_rows("full_2688", [results[row["sample_id"]] for row in rows])
    scorer_output = out / "full_2688_scorer_tmp.json"
    cmd = [
        python, "score_humanomniv2_intentbench.py",
        "--predictions", str(predictions), "--output", str(scorer_output),
    ]
    if args.qa:
        cmd.extend(("--qa", str(args.qa)))
    subprocess.run(cmd, env=cpu_env, check=True)
    metrics = json.loads(scorer_output.read_text(encoding="utf-8"))
    metrics["model"] = MODEL_NAME
    metrics_path = out / "full_2688_metrics.json"
    save_json(metrics_path, metrics)
    scorer_output.unlink()
    print(f"Finished {len(rows)}/{len(rows)}. Metrics: {metrics_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam3-python", type=Path)
    parser.add_argument("--inputs", type=Path, default=ROOT / "intentbench_2688_inputs.json")
    parser.add_argument("--model", type=Path, default=Path("../model_weights/MiniCPM-o-2_6"))
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    parser.add_argument("--qa", type=Path, help="Override the existing scorer's gold QA file")
    parser.add_argument("--parse-raw", type=Path)
    parser.add_argument("--parsed", type=Path)
    parser.add_argument("--pilot-check", action="store_true")
    args = parser.parse_args()

    if args.parse_raw:
        if not args.parsed:
            parser.error("--parse-raw requires --parsed")
        parse_file(args.parse_raw, args.parsed, args.pilot_check)
        return
    if not args.sam3_python:
        parser.error("--sam3-python is required for the benchmark run")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "full_run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another run is already using {args.out_dir}") from error
        run_locked(args)


if __name__ == "__main__":
    main()
