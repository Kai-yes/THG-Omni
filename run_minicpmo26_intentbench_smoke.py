"""Run the six selected IntentBench questions through MiniCPM-o 2.6."""

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


SMOKE_DIR = Path("outputs/intentbench/minicpmo26_baseline")
S20_PATH = Path("scripts/intentbench/S20_run_intentbench_matched_inference.py")
AUDIO_RATE = 16_000
FRAME_SIZE = 224


def save_json(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def av_units(video, seconds):
    import numpy as np
    from PIL import Image

    ffmpeg = ["ffmpeg", "-v", "error", "-nostdin", "-t", str(seconds), "-i", video]
    size = FRAME_SIZE
    video_filter = (
        f"fps=1:start_time=0:round=up,scale={size}:{size}:force_original_aspect_ratio=decrease,"
        f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
    )
    pixels = subprocess.check_output(ffmpeg + [
        "-map", "0:v:0", "-vf", video_filter, "-frames:v", str(seconds),
        "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ])
    samples = subprocess.check_output(ffmpeg + [
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(AUDIO_RATE),
        "-f", "f32le", "pipe:1",
    ])
    frames = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, size, size, 3)
    audio = np.frombuffer(samples, dtype="<f4")
    units = []
    for i, frame in enumerate(frames):
        chunk = audio[i * AUDIO_RATE:(i + 1) * AUDIO_RATE]
        if not len(chunk):
            break
        units.extend(("<unit>", Image.fromarray(frame), chunk.copy()))
    if not units:
        raise ValueError(f"No aligned frame and audio were decoded from {video}")
    return units


def infer(args):
    import torch
    from transformers import AutoModel, AutoTokenizer

    rows = json.loads(args.inputs.read_text(encoding="utf-8"))
    counts = Counter(row["dataset"] for row in rows)
    if counts != {"Socialiq": 2, "EMER": 2, "MDPE": 2}:
        raise ValueError(f"Unexpected smoke selection: {dict(counts)}")
    if not all(row["has_audio"] for row in rows):
        raise ValueError("This audio-video smoke expects all six rows to have audio")
    if not torch.cuda.is_available():
        raise RuntimeError("Run inference with a CUDA device assigned to this job")

    model_path = str(args.model.resolve(strict=True))
    print(f"Loading {model_path} on {torch.cuda.get_device_name(0)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        low_cpu_mem_usage=True, init_vision=True, init_audio=True, init_tts=False,
    ).eval().to("cuda:0")

    predictions = []
    for row in rows:
        units = av_units(row["video_path"], args.seconds)
        count = len(units) // 3
        print(f'{row["sample_id"]}: {count} frame/audio units', flush=True)
        messages = [{"role": "user", "content": [*units, "\n\n" + row["prompt"]]}]
        with torch.inference_mode():
            raw = model.chat(
                msgs=messages, tokenizer=tokenizer, omni_input=True,
                generate_audio=False, sampling=False, num_beams=1,
                max_new_tokens=32, max_slice_nums=1, use_image_id=False,
            ).strip()
        predictions.append({
            "id": row["sample_id"],
            "dataset": row["dataset"],
            "task_format": row["task_format"],
            "condition": "minicpmo26_no_graph_smoke",
            "raw_output": raw,
            "has_audio": True,
            "av_units": count,
            "protocol": {
                "model": model_path,
                "video_fps": 1,
                "clip_prefix_seconds": args.seconds,
                "frame_size": FRAME_SIZE,
                "audio_rate": AUDIO_RATE,
                "graph_supplied": False,
                "ground_truth_used": False,
            },
        })
        save_json(args.raw, predictions)
    print(f"Saved {len(predictions)} raw outputs to {args.raw}", flush=True)


def parse(args):
    # Use the original sam3 environment for the existing S20 answer parsers.
    spec = importlib.util.spec_from_file_location("intentbench_s20", S20_PATH)
    s20 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = s20
    spec.loader.exec_module(s20)

    rows = json.loads(args.raw.read_text(encoding="utf-8"))
    if len(rows) != 6:
        raise ValueError(f"Expected six raw predictions, got {len(rows)}")
    parsed = Counter()
    for row in rows:
        raw = row["raw_output"]
        tagged = re.findall(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.I | re.S)
        answer = tagged[-1].strip() if tagged else raw
        if row["task_format"] == "mdpe_yes_no":
            row["prediction_set"] = None
            row["prediction"] = s20.extract_yes_no(answer)
        else:
            options = s20.extract_option_set(answer)
            row["prediction_set"] = options
            row["prediction"] = ",".join(options) if options else None
        if row["prediction"] is not None:
            parsed[row["dataset"]] += 1
        print(f'{row["dataset"]} {row["id"]} -> {row["prediction"]!r}')
    save_json(args.output, rows)
    print(f"Parsed {sum(parsed.values())}/6 {dict(parsed)}")
    print(f"Saved parsed predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=SMOKE_DIR / "smoke_6_inputs.json")
    parser.add_argument("--model", type=Path, default=Path("../model_weights/MiniCPM-o-2_6"))
    parser.add_argument("--raw", type=Path, default=SMOKE_DIR / "smoke_6_raw.json")
    parser.add_argument("--output", type=Path, default=SMOKE_DIR / "smoke_6_predictions.json")
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--parse-only", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be at least 1")
    if args.parse_only:
        parse(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()
