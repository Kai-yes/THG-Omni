"""Run VideoLLaMA2.1-7B-AV on the frozen 2688-question IntentBench selection.

Use the official audio_visual branch with Transformers 4.42.3.
Media protocol: 8 uniform video frames; 8 uniform 2-second audio windows,
concatenated and zero-padded to 30 seconds, as in the official AV processor.
Scripts, checkpoints and evaluation outputs belong in the personal project.
"""

import thg_paths as _thg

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


MODEL_ROOT = _thg.VIDEOLLAMA
PROJECT_ROOT = _thg.ROOT
MODEL_NAME = "VideoLLaMA2.1-7B-AV"
CONDITION = "videollama21_av_no_graph"
MAX_FRAMES = 8
MAX_NEW_TOKENS = 32
AUDIO_RATE = 16_000


class VideoLLaMAAV:
    def __init__(self, args):
        import torch
        import transformers
        from transformers import AutoTokenizer
        from videollama2.model.videollama2_qwen2 import (
            Videollama2Qwen2Config, Videollama2Qwen2ForCausalLM,
        )

        if transformers.__version__ != "4.42.3":
            raise RuntimeError(f"Use Transformers 4.42.3, found {transformers.__version__}")
        config = Videollama2Qwen2Config.from_pretrained(str(args.model), local_files_only=True)
        config.mm_vision_tower = str(args.vision)
        config.mm_audio_tower = str(args.audio)
        if config.num_frames != MAX_FRAMES:
            raise ValueError(f"Expected the AV checkpoint's 8-frame config, found {config.num_frames}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(args.model), use_fast=False, local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.unk_token or self.tokenizer.eos_token
        # The official loader creates the vision tower after loading the AV model.
        # Use its Qwen2 class directly to override local encoder paths in memory.
        verbosity = transformers.utils.logging.get_verbosity()
        transformers.utils.logging.set_verbosity_error()
        try:
            self.model, loading = Videollama2Qwen2ForCausalLM.from_pretrained(
                str(args.model), config=config, torch_dtype=torch.float16,
                device_map={"": 0}, low_cpu_mem_usage=True, local_files_only=True,
                attn_implementation="sdpa", output_loading_info=True,
            )
        finally:
            transformers.utils.logging.set_verbosity(verbosity)
        missing = loading.get("missing_keys", [])
        unexpected = [key for key in loading.get("unexpected_keys", [])
                      if not key.startswith("model.vision_tower.")]
        if missing or unexpected or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise RuntimeError(f"AV checkpoint load mismatch: {loading}")
        vision = self.model.get_vision_tower()
        if not vision.is_loaded:
            vision.load_model()
        self.device, self.dtype = torch.device("cuda:0"), torch.float16
        vision.to(device=self.device, dtype=self.dtype)
        self.image_processor = vision.image_processor
        self.model.eval()
        self.prefill_tokens = 0
        print("Loaded local AV checkpoint and SigLIP; no missing language/audio/projector weights", flush=True)

    def prepare_video(self, path):
        import numpy as np
        import torch
        import torchaudio.compliance.kaldi as kaldi
        from pytorchvideo.data.clip_sampling import ConstantClipsPerVideoSampler
        from videollama2.mm_utils import process_video, load_audio_from_video, get_clip_timepoints

        # Same aspect-ratio setting as the official model_init video processor.
        video = process_video(
            path, processor=self.image_processor, aspect_ratio=None,
            num_frames=MAX_FRAMES, va=False,
        )
        # Reproduce process_audio_from_video's 8 x 2 s sampling. Decode failures
        # propagate here instead of triggering its silent zero-audio fallback.
        waveform, sample_rate = load_audio_from_video(path, sr=AUDIO_RATE)
        if sample_rate != AUDIO_RATE or not len(waveform) or not np.isfinite(waveform).all():
            raise ValueError(f"Invalid decoded audio: {path}")
        sampler = ConstantClipsPerVideoSampler(clip_duration=2, clips_per_video=8)
        intervals = get_clip_timepoints(sampler, len(waveform) / sample_rate)
        chunks = [torch.from_numpy(waveform[int(start * sample_rate):int(end * sample_rate)].copy())
                  for start, end in intervals]
        if len(chunks) != 8 or any(chunk.numel() == 0 for chunk in chunks):
            raise ValueError(f"Invalid official audio sampling: {path}, {intervals}")
        wav = torch.cat(chunks)
        sampled_seconds = wav.numel() / sample_rate
        # Eight 2-second windows always fit the official 30-second audio input.
        # Refuse unexpected input rather than introducing random cropping.
        if wav.numel() > 30 * sample_rate:
            raise ValueError("Sampled audio unexpectedly exceeds 30 seconds")
        wav = torch.nn.functional.pad(wav, (0, 30 * sample_rate - wav.numel()))
        audio = kaldi.fbank(
            wav.unsqueeze(0) * 2 ** 15, num_mel_bins=128,
            sample_frequency=AUDIO_RATE, frame_length=25, frame_shift=10,
        ).to(torch.bfloat16).unsqueeze(0)
        if video.shape[0] != MAX_FRAMES or not torch.isfinite(audio).all():
            raise ValueError(f"Invalid AV features: {path}")
        return {
            "tensors": {"video": video.to(device=self.device, dtype=self.dtype),
                        "audio": audio.to(device=self.device, dtype=self.dtype)},
            "video_frames": int(video.shape[0]), "audio_frames": int(audio.shape[1]),
            "audio_intervals_s": [[float(start), float(end)] for start, end in intervals],
            "sampled_audio_seconds": sampled_seconds,
        }

    def answer(self, question, media):
        import torch
        from videollama2.constants import DEFAULT_VIDEO_TOKEN, MODAL_INDEX_MAP
        from videollama2.mm_utils import tokenizer_multimodal_token

        message = [{"role": "user", "content": DEFAULT_VIDEO_TOKEN + "\n" + question}]
        prompt = self.tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        ids = tokenizer_multimodal_token(
            prompt, self.tokenizer, DEFAULT_VIDEO_TOKEN, return_tensors="pt",
        ).unsqueeze(0).long().to(self.device)
        if int((ids == MODAL_INDEX_MAP[DEFAULT_VIDEO_TOKEN]).sum()) != 1:
            raise ValueError("Expected one AV video marker")

        self.prefill_tokens = 0

        def check_context(module, positional, keywords):
            embeddings = keywords.get("inputs_embeds")
            if embeddings is not None and not self.prefill_tokens:
                self.prefill_tokens = int(embeddings.shape[1])
                if self.prefill_tokens + MAX_NEW_TOKENS > self.model.config.max_position_embeddings:
                    raise ValueError(f"Expanded AV context exceeds model limit: {self.prefill_tokens}")

        hook = self.model.get_model().register_forward_pre_hook(check_context, with_kwargs=True)
        try:
            with torch.inference_mode():
                generated = self.model.generate(
                    inputs=ids, attention_mask=torch.ones_like(ids),
                    images=[(media["tensors"], "video")], do_sample=False, num_beams=1,
                    max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                    pad_token_id=self.tokenizer.eos_token_id, eos_token_id=self.tokenizer.eos_token_id,
                    return_dict_in_generate=False, output_scores=False,
                )
        finally:
            hook.remove()
        if not self.prefill_tokens:
            raise RuntimeError("No AV prefill was observed")
        # The upstream Qwen2 generate calls HF generation with inputs_embeds;
        # its returned sequence contains generated tokens, without prompt IDs.
        return self.tokenizer.decode(generated[0], skip_special_tokens=True).strip(), self.prefill_tokens


def run_locked(args):
    from run_minicpmo26_intentbench_full import DATASET_COUNTS, pilot_rows, question_prompt
    from run_minicpmo26_intentbench_smoke import save_json

    manifest_bytes = args.inputs.read_bytes()
    rows = json.loads(manifest_bytes)
    if len(rows) != 2688 or Counter(row["dataset"] for row in rows) != DATASET_COUNTS:
        raise ValueError("Expected Socialiq=2356, EMER=133, MDPE=199")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    if any(not row["has_audio"] or not 0 < row["duration_s"] <= 750 for row in rows):
        raise ValueError("Expected a full audio-video clip for every sample")
    pilot = pilot_rows(rows)
    print(f"Frozen selection: {len(rows)} questions, {len({row['video_path'] for row in rows})} videos", flush=True)
    for row in pilot:
        print(f"Pilot: {row['dataset']} {row['sample_id']} {row['duration_s']:.1f}s", flush=True)

    for name in ("model", "vision", "audio", "source"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    for path in (
        args.model / "config.json", args.model / "model.safetensors.index.json",
        args.vision / "config.json", args.vision / "preprocessor_config.json",
        args.audio, args.source / "videollama2/model/videollama2_qwen2.py",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    config = json.loads((args.model / "config.json").read_text())
    if config.get("num_frames") != MAX_FRAMES:
        raise ValueError("Expected the AV checkpoint with num_frames=8")
    from importlib.metadata import version
    protocol = {
        "model": str(args.model), "vision_encoder": str(args.vision), "audio_encoder": str(args.audio),
        "model_config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "source_branch": "audio_visual", "video_sampling": "official_uniform_full_timeline",
        "max_frames": MAX_FRAMES, "video_aspect_ratio": "official_model_init_none",
        "audio_scope": "official_8_uniform_2s_windows_concatenated_and_zero_padded_to_30s",
        "audio_windows": 8, "audio_window_seconds": 2, "audio_rate": AUDIO_RATE,
        "dtype": "float16", "attention": "sdpa", "torch": version("torch"),
        "transformers": version("transformers"), "conversation": "official_qwen2_chat_template",
        "sampling": False, "num_beams": 1, "max_new_tokens": MAX_NEW_TOKENS,
        "context_limit": config["max_position_embeddings"], "reject_context_overflow": True,
        "socialiq_answer_format": "one_option_letter", "graph_supplied": False,
        "ground_truth_used": False,
    }
    signature = json.dumps({
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "protocol": protocol,
    }, sort_keys=True)
    cpu_python = str(args.sam3_python.resolve(strict=True))
    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    script = str(Path(__file__).resolve())

    def parse_rows(name, records, pilot_check=False):
        raw = args.out_dir / f"{name}_raw.json"
        parsed = args.out_dir / f"{name}_predictions.json"
        save_json(raw, records)
        command = [cpu_python, script, "--project-root", str(args.project_root),
                   "--parse-raw", str(raw), "--parsed", str(parsed)]
        if pilot_check:
            command.append("--pilot-check")
        subprocess.run(command, env=cpu_env, cwd=args.project_root, check=True)
        return parsed

    with closing(sqlite3.connect(args.out_dir / "full_checkpoint.sqlite3")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (signature TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
            previous = db.execute("SELECT signature FROM metadata").fetchone()
            saved_count = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            if previous is None:
                db.execute("INSERT INTO metadata VALUES (?)", (signature,))
            elif previous[0] != signature:
                if saved_count:
                    raise RuntimeError("Input or inference protocol changed. Use a new --out-dir.")
                db.execute("UPDATE metadata SET signature=?", (signature,))
        results = {key: json.loads(value) for key, value in db.execute("SELECT id, result FROM predictions")}
        wanted = {row["sample_id"] for row in rows}
        if not set(results).issubset(wanted):
            raise ValueError("Checkpoint contains IDs outside the frozen selection")
        print(f"Checkpoint {len(results)}/{len(rows)}", flush=True)
        pending = pilot if args.pilot_only else rows
        if any(row["sample_id"] not in results for row in pending):
            import torch

            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
            free_mib = torch.cuda.mem_get_info(0)[0] // (1024 * 1024)
            if free_mib < 24 * 1024:
                raise RuntimeError(f"Only {free_mib} MiB free. Need at least 24576 MiB to start.")
            print(f"Loading {MODEL_NAME} on {torch.cuda.get_device_name(0)}, free={free_mib} MiB", flush=True)
            model = VideoLLaMAAV(args)
            last_video, media = None, None

            def predict(batch):
                nonlocal last_video, media
                for row in batch:
                    sample_id = row["sample_id"]
                    if sample_id in results:
                        continue
                    if row["video_path"] != last_video:
                        media = None
                        media = model.prepare_video(row["video_path"])
                        last_video = row["video_path"]
                    print(
                        f"[{len(results) + 1}/{len(rows)}] {sample_id}: "
                        f"{media['video_frames']} frames, {media['audio_frames']} audio fbank frames",
                        flush=True,
                    )
                    raw, input_tokens = model.answer(question_prompt(row), media)
                    record = {
                        "id": sample_id, "dataset": row["dataset"], "task_format": row["task_format"],
                        "condition": CONDITION, "raw_output": raw, "has_audio": True,
                        "video_frames": media["video_frames"], "audio_frames": media["audio_frames"],
                        "audio_intervals_s": media["audio_intervals_s"],
                        "sampled_audio_seconds": media["sampled_audio_seconds"],
                        "input_tokens": input_tokens, "protocol": protocol,
                    }
                    with db:
                        db.execute("INSERT INTO predictions VALUES (?, ?)", (sample_id, json.dumps(record)))
                    results[sample_id] = record
                    print(f"Saved {sample_id}: {raw!r}", flush=True)

            predict(pilot)
            parse_rows("av_pilot", [results[row["sample_id"]] for row in pilot], pilot_check=True)
            print(f"Pilot passed. Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            if args.pilot_only:
                return
            print("AV pilot passed. Continuing the full manifest.", flush=True)
            predict(sorted(rows, key=lambda row: row["video_path"]))
            print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            del model

    if args.pilot_only:
        parse_rows("av_pilot", [results[row["sample_id"]] for row in pilot], pilot_check=True)
        return
    predictions = parse_rows("full_2688", [results[row["sample_id"]] for row in rows])
    metrics_path = args.out_dir / "full_2688_metrics.json"
    command = [cpu_python, "-c", SCORE_CODE, "--predictions", str(predictions), "--output", str(metrics_path)]
    if args.qa:
        command.extend(("--qa", str(args.qa)))
    subprocess.run(command, env=cpu_env, cwd=args.project_root, check=True)
    print(f"Finished {len(rows)}/{len(rows)}. Metrics: {metrics_path}", flush=True)


SCORE_CODE = """
from pathlib import Path
source = Path('score_humanomniv2_intentbench.py')
code = source.read_text(encoding='utf-8')
assert 'humanomniv2_no_graph' in code and 'model="HumanOmniV2"' in code
code = code.replace('humanomniv2_no_graph', 'videollama21_av_no_graph').replace(
    'model="HumanOmniV2"', 'model="VideoLLaMA2.1-7B-AV"')
exec(compile(code, str(source), 'exec'), {'__name__': '__main__', '__file__': str(source)})
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--source", type=Path, default=MODEL_ROOT / "code/VideoLLaMA2-audio_visual")
    parser.add_argument("--model", type=Path, default=MODEL_ROOT / "models/VideoLLaMA2.1-7B-AV")
    parser.add_argument("--vision", type=Path, default=MODEL_ROOT / "models/siglip-so400m-patch14-384")
    parser.add_argument("--audio", type=Path, default=MODEL_ROOT / "models/VideoLLaMA2.1-7B-AV/audio_tower.bin")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs/intentbench/videollama21_av_baseline")
    parser.add_argument("--sam3-python", type=Path, default=_thg.PYTHON)
    parser.add_argument("--qa", type=Path)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--parse-raw", type=Path)
    parser.add_argument("--parsed", type=Path)
    parser.add_argument("--pilot-check", action="store_true")
    args = parser.parse_args()
    args.project_root = args.project_root.resolve(strict=True)
    sys.path.insert(0, str(args.project_root))
    os.chdir(args.project_root)
    if args.parse_raw:
        if not args.parsed:
            parser.error("--parse-raw requires --parsed")
        from run_minicpmo26_intentbench_full import parse_file
        parse_file(args.parse_raw, args.parsed, args.pilot_check)
        return
    if args.inputs is None:
        args.inputs = args.project_root / "outputs/intentbench/minicpmo26_baseline/intentbench_2688_inputs.json"
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source.resolve(strict=True)))
    with (args.out_dir / "full_run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another run is already using {args.out_dir}") from error
        run_locked(args)


if __name__ == "__main__":
    main()
