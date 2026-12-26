"""VideoLLaMA2.1-7B-AV on the frozen NExT-QA 8564-question test selection.

Reuse S09's question formatting and answer parser, and S02's scoring helpers.
Preparation, parsing and scoring run under sam3 Python; GPU inference uses the
existing VideoLLaMA environment. Only the scoring process reads reference answers.
"""

import thg_paths as _thg

import argparse
import fcntl
import gc
import hashlib
import importlib.util
import json
import math
import os
import sqlite3
import subprocess
import sys
import wave
from collections import Counter
from contextlib import closing
from pathlib import Path


PROJECT = _thg.ROOT
CONDITION = "videollama21_av_no_graph"
STEM = "nextqa_videollama21_av_test_8564"
MODEL_ROOT = _thg.VIDEOLLAMA
MAX_FRAMES = 8
MAX_NEW_TOKENS = 32
AUDIO_RATE = 16000


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def import_script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_s09(args):
    module = import_script(args.project_root / "scripts/nextqa/S09_run_nextqa_model_comparison.py", "videollama_nextqa_s09")
    module.ROOT = args.project_root
    module.S20_PATH = args.project_root / "scripts/intentbench/S20_run_intentbench_matched_inference.py"
    return module


def pilot_rows(rows):
    groups = (("CH", "CW"), ("TC", "TN", "TP"), ("DC", "DL", "DO"))
    selected = []
    for members in groups:
        unique = {}
        for row in rows:
            if row["question_type"] in members and row["has_audio"]:
                unique.setdefault(row["video_id"], row)
        videos = sorted(unique.values(), key=lambda row: (row["duration_s"], row["sample_id"]))
        if len(videos) < 2:
            raise RuntimeError("Each coarse question group needs two audio-video pilot candidates")
        selected.extend((videos[len(videos) // 2], videos[-1]))
    silent = next((row for row in rows if not row["has_audio"]), None)
    if silent is None:
        raise RuntimeError("Expected the seven source videos without audio")
    group_index = next(i for i, members in enumerate(groups) if silent["question_type"] in members)
    selected[group_index * 2] = silent
    if len({row["sample_id"] for row in selected}) != 6:
        raise RuntimeError("Pilot contains duplicate questions")
    return selected


def prepare(args):
    s09 = load_s09(args)
    s20 = s09.import_s20()
    manifest_bytes = args.manifest.read_bytes()
    original = json.loads(manifest_bytes)
    if not isinstance(original, list) or len(original) != 8564:
        raise ValueError("Expected the original 8564-row frozen manifest, not its uploaded preview")
    if Counter(row["question_type"] for row in original) != s09.EXPECTED_TYPE_COUNTS:
        raise ValueError("Question-type distribution differs from the frozen test selection")
    if len({str(row["sample_id"]) for row in original}) != 8564:
        raise ValueError("Duplicate sample IDs")
    forbidden = {"answer", "answers", "answer_index", "answer_letter", "answer_text", "final_answer",
                 "solution", "prediction", "correctness", "ground_truth", "gold", "label", "target"}
    media = {}
    rows = []
    for row in original:
        if forbidden.intersection(row):
            raise ValueError(f"Reference/prediction field in inference input: {row['sample_id']}")
        options = row.get("options")
        if not isinstance(options, list) or len(options) != 5:
            raise ValueError(f"Expected five full options for {row['sample_id']}")
        video_id = str(row["video_id"])
        if video_id not in media:
            path = Path(row["video_path"])
            if not path.is_file() and args.video_root:
                candidates = (args.video_root / path.parent.name / path.name, args.video_root / path.name)
                path = next((p for p in candidates if p.is_file()), path)
            if not path.is_file():
                raise FileNotFoundError(f"{path}; use --video-root for the local videos directory if paths moved")
            path = path.resolve()
            wav = args.audio_cache / f"{path.stem}.wav"
            has_audio = wav.is_file()
            if has_audio:
                with wave.open(str(wav), "rb") as stream:
                    if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, AUDIO_RATE, 2):
                        raise ValueError(f"Expected 16 kHz mono PCM16 cache: {wav}")
                    duration = stream.getnframes() / AUDIO_RATE
            else:
                probe = json.loads(subprocess.check_output([
                    "ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration",
                    "-of", "json", str(path),
                ], text=True, timeout=30))
                if any(item.get("codec_type") == "audio" for item in probe.get("streams", [])):
                    raise FileNotFoundError(f"Source has audio but its cache is missing: {wav}")
                duration = float(probe.get("format", {}).get("duration", 0))
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid media duration: {path}")
            media[video_id] = dict(video_path=str(path), audio_path=str(wav.resolve()) if has_audio else None,
                                   has_audio=has_audio, duration_s=duration)
        elif Path(row["video_path"]).name != Path(media[video_id]["video_path"]).name:
            raise ValueError(f"Conflicting video paths for video ID {video_id}")
        sample = dict(sample_id=str(row["sample_id"]), dataset="NExT-QA", split="test", video_id=video_id,
                      question_id=str(row["question_id"]), question_type=str(row["question_type"]),
                      task_group=str(row["task_group"]), question=str(row["question"]).strip(),
                      options=[str(option).strip() for option in options], **media[video_id])
        sample["prompt"] = s09.build_user_text(s20, sample, "")
        rows.append(sample)
    audio_count = sum(item["has_audio"] for item in media.values())
    if len(media) != 1000 or audio_count != 993:
        raise ValueError(f"Expected 1000 videos: 993 with audio and 7 without; found {len(media)}, {audio_count}")
    model_config = args.model / "config.json"
    if not model_config.is_file():
        raise FileNotFoundError(model_config)
    if json.loads(model_config.read_text()).get("num_frames") != MAX_FRAMES:
        raise ValueError("Expected the AV checkpoint with num_frames=8")
    for path in (args.source / "videollama2/model/videollama2_qwen2.py",
                 args.vision / "config.json", args.vision / "preprocessor_config.json", args.audio):
        if not path.is_file():
            raise FileNotFoundError(path)
    protocol = dict(
        schema_version="videollama_nextqa_frozen_v1", model="VideoLLaMA2.1-7B-AV", condition=CONDITION,
        manifest=str(args.manifest), manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        num_samples=8564, num_videos=1000, videos_with_audio=993, videos_without_audio=7,
        model_path=str(args.model), model_config_sha256=hashlib.sha256(model_config.read_bytes()).hexdigest(),
        video_sampling="uniform_across_full_video", max_frames=MAX_FRAMES,
        audio_cache=str(args.audio_cache), audio_scope="official_8_uniform_2s_windows_across_full_audio", audio_rate=AUDIO_RATE,
        audio_chunk_seconds=2, audio_windows=8, audio_zero_pad_seconds=30,
        no_audio_policy="native_video_tensor_without_audio_encoder_input",
        dtype="float16", attention="sdpa", conversation="official_qwen2_chat_template", system_prompt=s09.SYSTEM_PROMPT,
        video_aspect_ratio="official_model_init_none", transformers="4.42.3",
        vision_encoder=str(args.vision), audio_encoder=str(args.audio), source=str(args.source),
        question_format="S09.build_user_text(no_graph)", answer_parser="S09.extract_single_choice",
        max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
        reject_expanded_input_truncation=True, graph_supplied=False,
        ground_truth_used_for_inference=False, historical_predictions_used_for_inference=False,
    )
    save_json(args.out_dir / "prepared_inputs.json", dict(protocol=protocol, samples=rows))
    print(f"Prepared {len(rows)} questions, {len(media)} videos; audio {audio_count}/1000", flush=True)
    print("Question types:", dict(Counter(row["question_type"] for row in rows)), flush=True)
    for row in pilot_rows(rows):
        print(f"Pilot {row['sample_id']} {row['question_type']} {row['duration_s']:.1f}s audio={row['has_audio']}", flush=True)
    print("PREFLIGHT PASS; reference answers were not read", flush=True)


def parse_predictions(args):
    s09 = load_s09(args)
    s20 = s09.import_s20()
    rows = json.loads(args.parse_raw.read_text(encoding="utf-8"))
    for row in rows:
        prediction = s09.extract_single_choice(s20, row["raw_output"])
        row["prediction"] = prediction if prediction in tuple("ABCDE") else None
        if args.pilot_check:
            print(f"Pilot {row['sample_id']}: {row['prediction']!r} (raw={row['raw_output']!r})", flush=True)
    save_json(args.parsed, rows)
    count = sum(row["prediction"] is not None for row in rows)
    print(f"Parsed {count}/{len(rows)}", flush=True)
    if args.pilot_check and count != len(rows):
        raise RuntimeError("Pilot parsing failed; inspect raw outputs before the full run")


def score_predictions(args):
    import numpy as np
    s02 = import_script(args.project_root / "scripts/nextqa/S02_score_nextqa.py", "videollama_nextqa_s02")
    predictions = s02.load_rows(args.predictions)
    references = s02.load_rows(args.answers)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    def index(rows):
        result = {s02.sample_id(row): row for row in rows}
        if len(rows) != 8564 or len(result) != 8564:
            raise ValueError("Expected 8564 unique rows")
        return result
    pred, gold, frozen = index(predictions), index(references), index(manifest)
    if set(pred) != set(gold) or set(pred) != set(frozen):
        raise ValueError("Prediction/reference IDs differ from the frozen selection")
    ids = list(frozen)
    for sid in ids:
        if pred[sid]["condition"] != CONDITION or pred[sid]["question_type"] != frozen[sid]["question_type"]:
            raise ValueError(f"Condition or question-type mismatch: {sid}")
    types = np.array([frozen[sid]["question_type"] for sid in ids])
    normalized = [s02.normalize_prediction(pred[sid].get("prediction")) for sid in ids]
    correct = np.array([normalized[i] == s02.normalize_gold(gold[sid]) for i, sid in enumerate(ids)])
    def subset(mask):
        return dict(count=int(mask.sum()), correct=int(correct[mask].sum()),
                    accuracy_percent=s02.accuracy(correct, mask))
    metrics = {"Overall": subset(np.ones(len(ids), dtype=bool))}
    for group, members in s02.GROUPS.items():
        metrics[group] = subset(np.isin(types, list(members)))
    fine = {name: subset(types == name) for name in s02.TYPE_ORDER}
    result = dict(model="VideoLLaMA2.1-7B-AV", condition=CONDITION, num_samples=len(ids),
                  invalid_predictions=sum(value is None for value in normalized),
                  prediction_sha256=s02.sha256(args.predictions), answer_sha256=s02.sha256(args.answers),
                  manifest_sha256=s02.sha256(args.manifest), metrics=metrics, fine_grained=fine)
    path = args.out_dir / f"{STEM}_metrics.json"
    save_json(path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print("Metrics:", path, flush=True)


def make_model(args, system_prompt):
    import torch

    sys.path.insert(0, str(args.source))
    from run_videollama21_av_intentbench import VideoLLaMAAV

    class VideoLLaMANextQA(VideoLLaMAAV):
        def prepare_media(self, row):
            import numpy as np
            import torchaudio.compliance.kaldi as kaldi
            from pytorchvideo.data.clip_sampling import ConstantClipsPerVideoSampler
            from videollama2.mm_utils import process_video, get_clip_timepoints

            video = process_video(
                row["video_path"], processor=self.image_processor, aspect_ratio=None,
                num_frames=MAX_FRAMES, va=False,
            )
            if int(video.shape[0]) != MAX_FRAMES:
                raise RuntimeError("Expected eight uniformly sampled video frames")
            video = video.to(device=self.device, dtype=self.dtype)
            if not row["has_audio"]:
                # Upstream AV models accept (video_tensor, 'video') without
                # encoding or inserting audio. A dictionary is used only for AV.
                return dict(tensors=video, video_frames=MAX_FRAMES, has_audio=False,
                            audio_chunks=0, audio_frames=0, audio_intervals_s=[], sampled_audio_seconds=0.0)

            with wave.open(row["audio_path"], "rb") as stream:
                if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, AUDIO_RATE, 2):
                    raise ValueError("Expected 16 kHz mono PCM16 cached audio")
                waveform = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
            if not len(waveform) or not np.isfinite(waveform).all():
                raise ValueError("Invalid decoded audio")
            sampler = ConstantClipsPerVideoSampler(clip_duration=2, clips_per_video=8)
            intervals = get_clip_timepoints(sampler, len(waveform) / AUDIO_RATE)
            chunks = [torch.from_numpy(waveform[int(start * AUDIO_RATE):int(end * AUDIO_RATE)].copy())
                      for start, end in intervals]
            if len(chunks) != 8 or any(chunk.numel() == 0 for chunk in chunks):
                raise ValueError(f"Invalid official audio windows: {row['video_id']}, {intervals}")
            sampled = torch.cat(chunks)
            sampled_seconds = sampled.numel() / AUDIO_RATE
            if sampled.numel() > 30 * AUDIO_RATE:
                raise ValueError("Sampled audio exceeds the official 30-second audio input")
            sampled = torch.nn.functional.pad(sampled, (0, 30 * AUDIO_RATE - sampled.numel()))
            audio = kaldi.fbank(
                sampled.unsqueeze(0) * 2 ** 15, num_mel_bins=128,
                sample_frequency=AUDIO_RATE, frame_length=25, frame_shift=10,
            ).to(torch.bfloat16).unsqueeze(0)
            if not torch.isfinite(audio).all():
                raise ValueError("Non-finite audio features")
            return dict(tensors=dict(video=video, audio=audio.to(device=self.device, dtype=self.dtype)),
                        video_frames=MAX_FRAMES, has_audio=True, audio_chunks=8, audio_frames=int(audio.shape[1]),
                        audio_intervals_s=[[float(start), float(end)] for start, end in intervals],
                        sampled_audio_seconds=sampled_seconds)

        def answer(self, question, media):
            from videollama2.constants import DEFAULT_VIDEO_TOKEN, MODAL_INDEX_MAP
            from videollama2.mm_utils import tokenizer_multimodal_token

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": DEFAULT_VIDEO_TOKEN + "\n" + question},
            ]
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tokenizer_multimodal_token(prompt, self.tokenizer, DEFAULT_VIDEO_TOKEN,
                                             return_tensors="pt").unsqueeze(0).long().to(self.device)
            if int((ids == MODAL_INDEX_MAP[DEFAULT_VIDEO_TOKEN]).sum().item()) != 1:
                raise RuntimeError("Expected one video/AV marker")
            prefill = []

            def guard(module, positional, keywords):
                embeddings = keywords.get("inputs_embeds")
                if embeddings is not None and not prefill:
                    prefill.append(int(embeddings.shape[1]))
                    if prefill[0] + MAX_NEW_TOKENS > self.model.config.max_position_embeddings:
                        raise RuntimeError(f"Expanded input exceeds context limit: {prefill[0]}")

            hook = self.model.get_model().register_forward_pre_hook(guard, with_kwargs=True)
            try:
                with torch.inference_mode():
                    generated = self.model.generate(
                        inputs=ids, attention_mask=torch.ones_like(ids), images=[(media["tensors"], "video")],
                        do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                        pad_token_id=self.tokenizer.eos_token_id, eos_token_id=self.tokenizer.eos_token_id,
                        return_dict_in_generate=False, output_scores=False,
                    )
            finally:
                hook.remove()
            if not prefill:
                raise RuntimeError("Expanded multimodal input was not observed")
            return self.tokenizer.decode(generated[0], skip_special_tokens=True).strip(), prefill[0]

    return VideoLLaMANextQA(args)


def cpu_command(args, mode, extra=()):
    command = [str(args.sam3_python), str(Path(__file__).resolve()),
               "--project-root", str(args.project_root), "--manifest", str(args.manifest),
               "--model", str(args.model), "--out-dir", str(args.out_dir),
               "--audio-cache", str(args.audio_cache), "--answers", str(args.answers)]
    command.extend(("--source", str(args.source), "--vision", str(args.vision), "--audio", str(args.audio)))
    if args.video_root:
        command.extend(("--video-root", str(args.video_root)))
    return command + [mode] + list(extra)


def run(args):
    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    subprocess.run(cpu_command(args, "--prepare-only"), env=cpu_env, cwd=args.project_root, check=True)
    prepared = json.loads((args.out_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    rows, protocol = prepared["samples"], prepared["protocol"]
    pilot = pilot_rows(rows)
    signature = json.dumps(protocol, sort_keys=True)
    protocol_path = args.out_dir / f"{STEM}_protocol.json"

    def parse(name, records, pilot_check=False):
        raw = args.out_dir / f"{name}_raw.json"
        parsed = args.out_dir / (f"{STEM}.json" if name == STEM else f"{name}_predictions.json")
        save_json(raw, records)
        extra = [str(raw), "--parsed", str(parsed)]
        if pilot_check:
            extra.append("--pilot-check")
        subprocess.run(cpu_command(args, "--parse-raw", extra), env=cpu_env, cwd=args.project_root, check=True)
        return parsed

    with closing(sqlite3.connect(args.out_dir / "checkpoint.sqlite3")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (signature TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
            previous = db.execute("SELECT signature FROM metadata").fetchone()
            count = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            if previous is None:
                db.execute("INSERT INTO metadata VALUES (?)", (signature,))
            elif previous[0] != signature:
                if count:
                    raise RuntimeError("Manifest or inference protocol changed; use a different --out-dir")
                db.execute("UPDATE metadata SET signature=?", (signature,))
        save_json(protocol_path, protocol)
        results = {sid: json.loads(value) for sid, value in db.execute("SELECT id, result FROM predictions")}
        if not set(results).issubset({row["sample_id"] for row in rows}):
            raise ValueError("Checkpoint contains unexpected sample IDs")
        print(f"Checkpoint: {len(results)}/{len(rows)}", flush=True)
        pending = pilot if args.pilot_only else rows
        if any(row["sample_id"] not in results for row in pending):
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
            free = torch.cuda.mem_get_info(0)[0] // 2 ** 20
            if free < 24 * 1024:
                raise RuntimeError(f"Only {free} MiB free; need at least 24576 MiB to start")
            print("Loading VideoLLaMA2.1-7B-AV on", torch.cuda.get_device_name(0), f"free={free} MiB", flush=True)
            model = make_model(args, protocol["system_prompt"])
            last_video, media = None, None
            def predict(batch):
                nonlocal last_video, media
                for row in batch:
                    sid = row["sample_id"]
                    if sid in results:
                        continue
                    if row["video_id"] != last_video:
                        media = None
                        print(f"Preparing video {row['video_id']}: {row['video_path']}", flush=True)
                        media = model.prepare_media(row)
                        last_video = row["video_id"]
                    print(f"[{len(results)+1}/{len(rows)}] {sid} {row['question_type']}: "
                          f"{media['video_frames']} frames, {media['audio_chunks']} audio chunks", flush=True)
                    raw, input_tokens = model.answer(row["prompt"], media)
                    record = {key: row[key] for key in ("sample_id", "dataset", "split", "video_id", "question_id",
                                                        "question_type", "task_group")}
                    record.update(condition=CONDITION, raw_output=raw, has_audio=row["has_audio"],
                                  source_video_has_audio=row["has_audio"], video_frames=media["video_frames"],
                                  audio_chunks=media["audio_chunks"], input_tokens=input_tokens,
                                  audio_frames=media["audio_frames"], audio_intervals_s=media["audio_intervals_s"],
                                  sampled_audio_seconds=media["sampled_audio_seconds"],
                                  protocol=dict(graph_supplied=False, ground_truth_used=False,
                                                audio_source=row["audio_path"], max_new_tokens=MAX_NEW_TOKENS))
                    with db:
                        db.execute("INSERT INTO predictions VALUES (?, ?)", (sid, json.dumps(record, ensure_ascii=False)))
                    results[sid] = record
                    print(f"Saved {sid}: {raw!r}", flush=True)
            predict(pilot)
            parse("pilot_6", [results[row["sample_id"]] for row in pilot], True)
            print("Pilot passed" if args.pilot_only else "Pilot passed; continuing the frozen full selection", flush=True)
            if not args.pilot_only:
                predict(sorted(rows, key=lambda row: (row["video_path"], row["sample_id"])))
            print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            del model, media
            gc.collect()
            torch.cuda.empty_cache()
    if args.pilot_only:
        parse("pilot_6", [results[row["sample_id"]] for row in pilot], True)
        return
    predictions = parse(STEM, [results[row["sample_id"]] for row in rows])
    subprocess.run(cpu_command(args, "--score-only", ["--predictions", str(predictions)]),
                   env=cpu_env, cwd=args.project_root, check=True)
    print(f"Finished {len(rows)}/{len(rows)}. Predictions: {predictions}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--sam3-python", type=Path, default=_thg.PYTHON)
    parser.add_argument("--model", type=Path, default=MODEL_ROOT / "models/VideoLLaMA2.1-7B-AV")
    parser.add_argument("--source", type=Path, default=MODEL_ROOT / "code/VideoLLaMA2-audio_visual")
    parser.add_argument("--vision", type=Path, default=MODEL_ROOT / "models/siglip-so400m-patch14-384")
    parser.add_argument("--audio", type=Path, default=MODEL_ROOT / "models/VideoLLaMA2.1-7B-AV/audio_tower.bin")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--audio-cache", type=Path)
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--preflight-only", "--prepare-only", action="store_true", dest="prepare_only")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--parse-raw", type=Path)
    parser.add_argument("--parsed", type=Path)
    parser.add_argument("--pilot-check", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    args.project_root = args.project_root.resolve(strict=True)
    os.chdir(args.project_root)
    sys.path.insert(0, str(args.project_root))
    defaults = dict(manifest="outputs/nextqa/s00_frozen_manifest/nextqa_test_8564.json",
                    answers="outputs/nextqa/s00_frozen_manifest/nextqa_test_8564_answers.json",
                    audio_cache="outputs/nextqa/s00_audio_cache_16k_mono",
                    out_dir="outputs/nextqa/videollama21_av_baseline")
    for name, relative in defaults.items():
        value = getattr(args, name) or args.project_root / relative
        setattr(args, name, value.resolve())
    args.model = args.model.resolve()
    for name in ("source", "vision", "audio"):
        setattr(args, name, getattr(args, name).resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.parse_raw:
        if not args.parsed:
            parser.error("--parse-raw requires --parsed")
        parse_predictions(args)
    elif args.score_only:
        args.predictions = args.predictions or args.out_dir / f"{STEM}.json"
        score_predictions(args)
    elif args.prepare_only:
        prepare(args)
    else:
        with (args.out_dir / "run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another process is already using {args.out_dir}") from error
            run(args)


if __name__ == "__main__":
    main()
