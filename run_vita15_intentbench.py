"""Run VITA-1.5 on the frozen audio-video IntentBench selection."""

import thg_paths as _thg

import argparse
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path


VITA_ROOT = _thg.VITA
PROJECT_ROOT = _thg.ROOT
MODEL_NAME = "VITA-1.5"
CONDITION = "vita15_no_graph"
MAX_FRAMES = 16
MAX_NEW_TOKENS = 32
AUDIO_RATE = 16_000


def parse_vita_file(raw_path, parsed_path, pilot):
    from run_minicpmo26_intentbench_full import parse_file
    from run_minicpmo26_intentbench_smoke import save_json

    records = json.loads(raw_path.read_text(encoding="utf-8"))
    original_outputs = {row["id"]: row["raw_output"] for row in records}
    for row in records:
        tagged = re.findall(r"<answer>\s*(.*?)\s*</answer>", row["raw_output"], flags=re.I | re.S)
        answer = tagged[-1].strip() if tagged else row["raw_output"]
        row["normalized_output"] = re.sub(r"^\s*(?:[☞☜]\s*)+", "", answer)
        row["raw_output"] = row["normalized_output"]

    parsed_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="parse-", dir=parsed_path.parent) as temporary:
        temporary_raw = Path(temporary) / "raw.json"
        temporary_parsed = Path(temporary) / "parsed.json"
        save_json(temporary_raw, records)
        parse_file(temporary_raw, temporary_parsed, False)
        predictions = json.loads(temporary_parsed.read_text(encoding="utf-8"))

    for row in predictions:
        row["raw_output"] = original_outputs[row["id"]]
        if pilot:
            print(f'Pilot {row["id"]}: {row["prediction"]!r}', flush=True)
    save_json(parsed_path, predictions)
    if pilot and any(row["prediction"] is None for row in predictions):
        raise RuntimeError(f"Pilot parse failed. Check {parsed_path} before running the full set.")


class VitaVideoQA:
    def __init__(self, args):
        import torch
        from vita.constants import MAX_IMAGE_LENGTH
        from vita.model.builder import load_pretrained_model
        from vita.model.language_model.vita_qwen2 import VITAQwen2Config

        if MAX_IMAGE_LENGTH != MAX_FRAMES:
            raise ValueError(f"Expected VITA's 16-frame default, found {MAX_IMAGE_LENGTH}")
        config = VITAQwen2Config.from_pretrained(str(args.model), local_files_only=True)
        config.mm_vision_tower = str(args.vision)
        config.mm_audio_encoder = str(args.audio)
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            str(args.model), None, args.model.name, "qwen2p5_instruct",
            device_map={"": 0}, config=config, local_files_only=True,
            attn_implementation="sdpa",
        )
        self.model.eval()
        self.device = torch.device("cuda:0")
        self.dtype = torch.float16
        self.model.get_vision_tower().to(device=self.device, dtype=self.dtype)
        audio_encoder = self.model.get_audio_encoder().to(device=self.device, dtype=self.dtype)
        self.audio_processor = audio_encoder.audio_processor
        self.tmp_dir = args.out_dir / "tmp"
        self.tmp_dir.mkdir(exist_ok=True)
        print("Loaded local vision and audio encoders", flush=True)

    def prepare_video(self, path):
        import torch
        from video_audio_demo import _get_rawvideo_dec

        images, frames = _get_rawvideo_dec(
            path, self.image_processor, max_frames=MAX_FRAMES, min_frames=4,
            video_framerate=1,
            image_aspect_ratio=getattr(self.model.config, "image_aspect_ratio", None),
        )
        with tempfile.TemporaryDirectory(prefix="audio-", dir=self.tmp_dir) as temporary:
            wav = str(Path(temporary) / "source.wav")
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
                "-vn", "-ac", "1", "-ar", str(AUDIO_RATE), "-c:a", "pcm_s16le", wav,
            ], check=True)
            features, audio_tokens = self.audio_processor.process(wav)
        if not features.shape[0] or not audio_tokens:
            raise ValueError(f"Empty audio features for {path}")
        vision = self.model.get_vision_tower()
        patch_size = vision.config.patch_size
        frame_tokens = int(
            (images.shape[-2] // patch_size) * (images.shape[-1] // patch_size)
            * vision.scale_pix_shuffle ** 2
        )
        return {
            "images": images.to(device=self.device, dtype=self.dtype),
            "audios": {
                "audios": features.unsqueeze(0).to(device=self.device, dtype=self.dtype),
                "lengths": torch.tensor([features.shape[0]], dtype=torch.long, device=self.device),
                "lengths_for_llm": torch.tensor([audio_tokens], dtype=torch.long, device=self.device),
            },
            "video_frames": frames, "audio_frames": features.shape[0],
            "audio_tokens": int(audio_tokens), "frame_tokens": frame_tokens,
        }

    def answer(self, question, media):
        import torch
        from vita.constants import AUDIO_TOKEN_INDEX, DEFAULT_AUDIO_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from vita.conversation import SeparatorStyle, conv_templates
        from vita.util.mm_utils import KeywordsStoppingCriteria, tokenizer_image_audio_token

        conversation = conv_templates["qwen2p5_instruct"].copy()
        question = DEFAULT_IMAGE_TOKEN * media["video_frames"] + "\n" + question + DEFAULT_AUDIO_TOKEN
        conversation.append_message(conversation.roles[0], question)
        conversation.append_message(conversation.roles[1], None)
        ids = tokenizer_image_audio_token(
            conversation.get_prompt("video"), self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt",
        ).unsqueeze(0).to(self.device)

        image_markers = int((ids == IMAGE_TOKEN_INDEX).sum().item())
        audio_markers = int((ids == AUDIO_TOKEN_INDEX).sum().item())
        if image_markers != media["video_frames"] or audio_markers != 1:
            raise ValueError(f"Incorrect modality markers: images={image_markers}, audio={audio_markers}")
        expanded_tokens = (
            ids.shape[1] + image_markers * (media["frame_tokens"] - 1)
            + media["audio_tokens"] - 1
        )
        context_limit = self.model.config.max_position_embeddings - MAX_NEW_TOKENS
        input_limit = getattr(self.model.config, "tokenizer_model_max_length", None)
        if input_limit is not None:
            context_limit = min(context_limit, input_limit)
        if expanded_tokens > context_limit:
            raise ValueError(
                f"Expanded input has {expanded_tokens} tokens, limit={context_limit}. "
                "Stopped before VITA could truncate the question or audio."
            )

        stop = conversation.sep2 if conversation.sep_style == SeparatorStyle.TWO else conversation.sep
        # VITA's Qwen generate method returns generated tokens without a prompt prefix.
        stopping = KeywordsStoppingCriteria([stop], self.tokenizer, ids[:, :0])
        with torch.inference_mode():
            generated = self.model.generate(
                inputs=ids, attention_mask=torch.ones_like(ids), images=media["images"],
                audios=media["audios"], do_sample=False, num_beams=1,
                max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                stopping_criteria=[stopping], shared_v_pid_stride=None,
                return_dict_in_generate=False, output_scores=False,
            )
        raw = self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        if stop:
            raw = raw.removesuffix(stop).strip()
        return raw, expanded_tokens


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
        args.model / "config.json", args.vision / "config.json",
        args.vision / "preprocessor_config.json", args.audio / "train.yaml",
        args.audio / "global_cmvn", args.audio / "final.pt", args.source / "video_audio_demo.py",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    protocol = {
        "model": str(args.model), "vision_encoder": str(args.vision), "audio_encoder": str(args.audio),
        "model_config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "video_sampling": "official_1fps_uniform_downsampling_across_full_video",
        "max_frames": MAX_FRAMES, "min_frames": 4, "audio_scope": "full_clip",
        "audio_rate": AUDIO_RATE, "dtype": "float16", "attention": "sdpa",
        "conversation": "qwen2p5_instruct", "sampling": False, "num_beams": 1,
        "max_new_tokens": MAX_NEW_TOKENS, "reject_input_truncation": True,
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
            model = VitaVideoQA(args)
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
                        f"{media['video_frames']} frames, {media['audio_tokens']} audio tokens",
                        flush=True,
                    )
                    raw, input_tokens = model.answer(question_prompt(row), media)
                    record = {
                        "id": sample_id, "dataset": row["dataset"], "task_format": row["task_format"],
                        "condition": CONDITION, "raw_output": raw, "has_audio": True,
                        "video_frames": media["video_frames"], "audio_frames": media["audio_frames"],
                        "audio_tokens": media["audio_tokens"], "input_tokens": input_tokens, "protocol": protocol,
                    }
                    with db:
                        db.execute("INSERT INTO predictions VALUES (?, ?)", (sample_id, json.dumps(record)))
                    results[sample_id] = record
                    print(f"Saved {sample_id}: {raw!r}", flush=True)

            predict(pilot)
            parse_rows("fullclip_pilot", [results[row["sample_id"]] for row in pilot], pilot_check=True)
            print(f"Pilot passed. Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            if args.pilot_only:
                return
            print("Full-clip pilot passed. Continuing the full manifest.", flush=True)
            predict(sorted(rows, key=lambda row: row["video_path"]))
            print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            del model

    if args.pilot_only:
        parse_rows("fullclip_pilot", [results[row["sample_id"]] for row in pilot], pilot_check=True)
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
code = code.replace('humanomniv2_no_graph', 'vita15_no_graph').replace(
    'model="HumanOmniV2"', 'model="VITA-1.5"')
exec(compile(code, str(source), 'exec'), {'__name__': '__main__', '__file__': str(source)})
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--source", type=Path, default=VITA_ROOT / "code/VITA-main")
    parser.add_argument("--model", type=Path, default=VITA_ROOT / "models/VITA-1.5")
    parser.add_argument("--vision", type=Path, default=VITA_ROOT / "models/InternViT-300M-448px")
    parser.add_argument("--audio", type=Path, default=VITA_ROOT / "models/VITA-1.5/audio-encoder-Qwen2-7B-1107-weight-base-11wh-tunning")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs/intentbench/vita15_baseline")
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
        parse_vita_file(args.parse_raw, args.parsed, args.pilot_check)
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
