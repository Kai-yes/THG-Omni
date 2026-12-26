"""Run and score the Ola-7B audio-video IntentBench baseline."""

import argparse
import fcntl
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

from run_minicpmo26_intentbench_smoke import AUDIO_RATE, save_json
from run_minicpmo26_intentbench_full import DATASET_COUNTS, parse_file, pilot_rows, question_prompt


ROOT = Path("outputs/intentbench/ola7b_baseline")
INPUTS = Path("outputs/intentbench/minicpmo26_baseline/intentbench_2688_inputs.json")
MAX_FRAMES = 64
MIN_FREE_MIB = 28 * 1024
MODEL_NAME = "Ola-7B"
CONDITION = "ola7b_no_graph"


class OlaVideoQA:
    def __init__(self, model_path):
        import torch

        os.environ.update({
            "LOWRES_RESIZE": "384x32", "HIGHRES_BASE": "0x32",
            "VIDEO_RESIZE": "0x64", "VIDEO_MAXRES": "480", "VIDEO_MINRES": "288",
            "MAXRES": "1536", "MINRES": "0", "REGIONAL_POOL": "2x",
            "FORCE_NO_DOWNSAMPLE": "1", "LOAD_VISION_EARLY": "1", "SKIP_LOAD_VIT": "1",
        })
        from ola.model.builder import load_pretrained_model

        original_dir = Path.cwd()
        # The official config uses paths relative to the model directory.
        try:
            os.chdir(model_path)
            self.tokenizer, model, self.processor, _ = load_pretrained_model(model_path, None)
        finally:
            os.chdir(original_dir)
        self.model = model.eval().to(device="cuda", dtype=torch.bfloat16)
        self.processor.do_resize = False
        self.processor.do_center_crop = False

    def prepare_video(self, path):
        import numpy as np
        import torch
        import whisper
        from decord import VideoReader, cpu
        from PIL import Image
        from ola.mm_utils import process_anyres_video

        reader = VideoReader(path, ctx=cpu(0))
        count = min(len(reader), MAX_FRAMES)
        if not count:
            raise ValueError(f"No video frames in {path}")
        indices = np.linspace(0, len(reader) - 1, count, dtype=int).tolist()
        frames = reader.get_batch(indices).asnumpy()
        video = torch.stack([
            process_anyres_video(Image.fromarray(frame), self.processor) for frame in frames
        ]).to(device="cuda", dtype=torch.bfloat16)
        pcm = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
            "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "f32le", "pipe:1",
        ])
        audio = np.frombuffer(pcm, dtype="<f4").copy()
        if not audio.size:
            raise ValueError(f"No audio samples in {path}")
        chunk_samples = 30 * AUDIO_RATE
        chunks = [
            torch.from_numpy(whisper.pad_or_trim(audio[i:i + chunk_samples]))
            for i in range(0, audio.size, chunk_samples)
        ]
        waveforms = torch.stack(chunks)
        mels = torch.stack([
            whisper.log_mel_spectrogram(chunk, n_mels=128).transpose(0, 1)
            for chunk in waveforms
        ])
        return {
            "images": video, "images_highres": video, "modalities": "video",
            "speech": [mels.to(device="cuda", dtype=torch.bfloat16)],
            "speech_lengths": [torch.full((len(chunks),), mels.shape[1], dtype=torch.long, device="cuda")],
            "speech_chunks": [torch.tensor([len(chunks)], dtype=torch.long, device="cuda")],
            "speech_wav": [waveforms.to("cuda")],
        }, count, len(chunks)

    def answer(self, question, media):
        import torch
        from ola.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_SPEECH_TOKEN, IMAGE_TOKEN_INDEX
        from ola.conversation import SeparatorStyle, conv_templates
        from ola.datasets.preprocess import tokenizer_speech_image_token
        from ola.mm_utils import KeywordsStoppingCriteria

        conversation = conv_templates["qwen_1_5"].copy()
        conversation.append_message(conversation.roles[0], DEFAULT_SPEECH_TOKEN + DEFAULT_IMAGE_TOKEN + "\n" + question)
        conversation.append_message(conversation.roles[1], None)
        ids = tokenizer_speech_image_token(
            conversation.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt",
        ).unsqueeze(0).to("cuda")
        stop = conversation.sep2 if conversation.sep_style == SeparatorStyle.TWO else conversation.sep
        pad = self.tokenizer.pad_token_id
        mask = ids.ne(151643 if pad is None else pad).long()
        with torch.inference_mode():
            tokens = self.model.generate(
                inputs=ids, attention_mask=mask, **media, use_cache=True,
                stopping_criteria=[KeywordsStoppingCriteria([stop], self.tokenizer, ids)],
                do_sample=False, num_beams=1, max_new_tokens=32,
            )
        answer = self.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
        return answer.removesuffix(stop).strip() if stop else answer


def run_locked(args):
    manifest_bytes = args.inputs.read_bytes()
    rows = json.loads(manifest_bytes)
    counts = Counter(row["dataset"] for row in rows)
    if counts != DATASET_COUNTS or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected IntentBench selection: {dict(counts)}")
    if any(not row["has_audio"] or not 0 < row["duration_s"] <= 750 for row in rows):
        raise ValueError("Expected audio and video duration within 750 seconds for every row")

    model_path = str(args.model.resolve(strict=True))
    protocol = {
        "model": model_path, "video_sampling": "uniform_across_full_video", "max_frames": MAX_FRAMES,
        "audio_rate": AUDIO_RATE, "audio_chunk_seconds": 30, "dtype": "bfloat16",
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

        pending = pilot if args.pilot_only else rows
        if any(row["sample_id"] not in results for row in pending):
            import torch

            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expose exactly one GPU using CUDA_VISIBLE_DEVICES")
            free_mib = torch.cuda.mem_get_info(0)[0] // (1024 * 1024)
            if free_mib < MIN_FREE_MIB:
                raise RuntimeError(f"Only {free_mib} MiB free; need {MIN_FREE_MIB} MiB to start")
            print(f"Loading {model_path} on {torch.cuda.get_device_name(0)} ({free_mib} MiB free)", flush=True)
            model = OlaVideoQA(model_path)
            last_video, media = None, None

            def predict(batch):
                nonlocal last_video, media
                for row in batch:
                    sample_id = row["sample_id"]
                    if sample_id in results:
                        continue
                    video = row["video_path"]
                    if video != last_video:
                        media = None
                        media = model.prepare_video(video)
                        last_video = video
                    payload, frames, chunks = media
                    print(f"[{len(results) + 1}/{len(rows)}] {sample_id}: {frames} frames, {chunks} audio chunks", flush=True)
                    raw = model.answer(question_prompt(row), payload)
                    record = {
                        "id": sample_id, "dataset": row["dataset"], "task_format": row["task_format"],
                        "condition": CONDITION, "raw_output": raw, "has_audio": True,
                        "video_frames": frames, "audio_chunks": chunks, "protocol": protocol,
                    }
                    with db:
                        db.execute("INSERT INTO predictions VALUES (?, ?)", (sample_id, json.dumps(record)))
                    results[sample_id] = record

            predict(pilot)
            parse_rows("fullclip_pilot", [results[row["sample_id"]] for row in pilot], pilot=True)
            if args.pilot_only:
                return
            print("Full-clip pilot passed. Continuing the full manifest.", flush=True)
            predict(ordered)
            print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            del model

    if args.pilot_only:
        parse_rows("fullclip_pilot", [results[row["sample_id"]] for row in pilot], pilot=True)
        return
    predictions = parse_rows("full_2688", [results[row["sample_id"]] for row in rows])
    scorer_output = out / "full_2688_scorer_tmp.json"
    cmd = [
        python, "-c", SCORE_CODE,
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


SCORE_CODE = """
from pathlib import Path
source = Path('score_humanomniv2_intentbench.py')
code = source.read_text(encoding='utf-8')
assert 'humanomniv2_no_graph' in code and 'model="HumanOmniV2"' in code
code = code.replace('humanomniv2_no_graph', 'ola7b_no_graph').replace(
    'model="HumanOmniV2"', 'model="Ola-7B"')
exec(compile(code, str(source), 'exec'), {'__name__': '__main__', '__file__': str(source)})
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam3-python", type=Path)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--model", type=Path, default=Path("../model_weights/Ola-7b"))
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    parser.add_argument("--qa", type=Path, help="Override the existing scorer's gold QA file")
    parser.add_argument("--parse-raw", type=Path)
    parser.add_argument("--parsed", type=Path)
    parser.add_argument("--pilot-check", action="store_true")
    parser.add_argument("--pilot-only", action="store_true")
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
