"""VITA-1.5 on the frozen NExT-QA 8564-question test selection.

Reuse S09's question formatting and answer parser, and S02's scoring helpers.
Preparation, parsing and scoring run under sam3 Python; GPU inference uses the
existing VITA environment. Only the scoring process reads reference answers.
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
CONDITION = "vita15_no_graph"
STEM = "nextqa_vita15_test_8564"
VITA_ROOT = _thg.VITA
MAX_FRAMES = 16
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
    module = import_script(args.project_root / "scripts/nextqa/S09_run_nextqa_model_comparison.py", "vita_nextqa_s09")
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
    for path in (args.source / "video_audio_demo.py", args.vision / "config.json",
                 args.vision / "preprocessor_config.json", args.audio / "train.yaml",
                 args.audio / "global_cmvn", args.audio / "final.pt"):
        if not path.is_file():
            raise FileNotFoundError(path)
    protocol = dict(
        schema_version="vita_nextqa_frozen_v1", model="VITA-1.5", condition=CONDITION,
        manifest=str(args.manifest), manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        num_samples=8564, num_videos=1000, videos_with_audio=993, videos_without_audio=7,
        model_path=str(args.model), model_config_sha256=hashlib.sha256(model_config.read_bytes()).hexdigest(),
        video_sampling="official_1fps_uniform_sampling_across_full_video", max_frames=MAX_FRAMES,
        min_frames=4, frame_budget="largest_count_fitting_full_audio_and_all_questions_for_video",
        audio_cache=str(args.audio_cache), audio_scope="full_available_audio", audio_rate=AUDIO_RATE,
        audio_chunk_seconds=None, no_audio_policy="no_audio_marker; encoder_placeholder_discarded_as_zero_length",
        dtype="float16", attention="sdpa", conversation="qwen2p5_instruct", system_prompt=s09.SYSTEM_PROMPT,
        vision_encoder=str(args.vision), audio_encoder=str(args.audio), source=str(args.source),
        input_token_budget=json.loads(model_config.read_text()).get("tokenizer_model_max_length"),
        transformers="4.44.2", answer_normalization="leading_VITA_hand_marker_only",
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
        row["normalized_output"] = normalize_vita_answer(row["raw_output"])
        prediction = s09.extract_single_choice(s20, row["normalized_output"])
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
    s02 = import_script(args.project_root / "scripts/nextqa/S02_score_nextqa.py", "vita_nextqa_s02")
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
    result = dict(model="VITA-1.5", condition=CONDITION, num_samples=len(ids),
                  invalid_predictions=sum(value is None for value in normalized),
                  prediction_sha256=s02.sha256(args.predictions), answer_sha256=s02.sha256(args.answers),
                  manifest_sha256=s02.sha256(args.manifest), metrics=metrics, fine_grained=fine)
    path = args.out_dir / f"{STEM}_metrics.json"
    save_json(path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print("Metrics:", path, flush=True)


def normalize_vita_answer(raw):
    import re
    tagged = re.findall(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.I | re.S)
    answer = tagged[-1].strip() if tagged else raw
    return re.sub(r"^\s*(?:[☞☜]\s*)+", "", answer)


def choose_frame_budget(available_frames, frame_tokens, audio_tokens, has_audio, limit, token_length):
    """Use the largest frame count fitting every question for this video."""
    for count in range(available_frames, 3, -1):
        expanded = token_length(count) + count * (frame_tokens - 1)
        if has_audio:
            expanded += audio_tokens - 1
        if expanded <= limit:
            return count
    raise RuntimeError(f"Full audio and four video frames exceed the checkpoint's {limit}-token input budget")


def make_model(args, system_prompt):
    import tempfile
    import torch
    import transformers

    if transformers.__version__ != "4.44.2":
        raise RuntimeError(f"Use the validated VITA environment with Transformers 4.44.2, found {transformers.__version__}")
    sys.path.insert(0, str(args.source))
    from run_vita15_intentbench import VitaVideoQA

    class VitaNextQA(VitaVideoQA):
        def __init__(self):
            super().__init__(args)
            self.context_limit = int(self.model.config.max_position_embeddings) - MAX_NEW_TOKENS
            configured = getattr(self.model.config, "tokenizer_model_max_length", None)
            if configured is not None:
                self.context_limit = min(self.context_limit, int(configured))
            # Keep the checkpoint budget, but reject overflow before LM forward
            # instead of allowing the upstream preparer to slice the input.
            self.model.config.tokenizer_model_max_length = None
            prepared = json.loads((args.out_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
            self.prompts_by_video = {}
            for row in prepared["samples"]:
                self.prompts_by_video.setdefault(row["video_id"], []).append(row["prompt"])
            # VITA's multimodal preparer requires one audio encoder item even
            # for video-only input. Without an audio marker its [0:0] slice is
            # appended, so none of the placeholder features enter the LM.
            with tempfile.TemporaryDirectory(prefix="silent-placeholder-", dir=self.tmp_dir) as directory:
                wav_path = Path(directory) / "silent.wav"
                with wave.open(str(wav_path), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(AUDIO_RATE)
                    stream.writeframes(b"\0\0" * AUDIO_RATE)
                self.silent_features, self.silent_tokens = self.audio_processor.process(str(wav_path))

        def input_ids(self, question, frames, has_audio):
            from vita.constants import DEFAULT_AUDIO_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
            from vita.conversation import conv_templates
            from vita.util.mm_utils import tokenizer_image_audio_token, tokenizer_image_token

            conversation = conv_templates["qwen2p5_instruct"].copy()
            # VITA selects system[1] for video; preserve that list interface.
            conversation.system = [system_prompt] * 3
            content = DEFAULT_IMAGE_TOKEN * frames + "\n" + question
            if has_audio:
                content += DEFAULT_AUDIO_TOKEN
            conversation.append_message(conversation.roles[0], content)
            conversation.append_message(conversation.roles[1], None)
            tokenize = tokenizer_image_audio_token if has_audio else tokenizer_image_token
            ids = tokenize(conversation.get_prompt("video"), self.tokenizer, IMAGE_TOKEN_INDEX,
                           return_tensors="pt").unsqueeze(0)
            return ids, conversation

        def prepare_media(self, row):
            from video_audio_demo import _get_rawvideo_dec

            def decode(count):
                return _get_rawvideo_dec(
                    row["video_path"], self.image_processor, max_frames=count, min_frames=4,
                    video_framerate=1, image_aspect_ratio=getattr(self.model.config, "image_aspect_ratio", None),
                )

            images, available = decode(MAX_FRAMES)
            if row["has_audio"]:
                features, audio_tokens = self.audio_processor.process(row["audio_path"])
            else:
                features, audio_tokens = self.silent_features, self.silent_tokens
            if not features.shape[0] or not audio_tokens:
                raise RuntimeError(f"Invalid VITA audio encoder features: {row['video_id']}")
            vision = self.model.get_vision_tower()
            patch = vision.config.patch_size
            frame_tokens = int((images.shape[-2] // patch) * (images.shape[-1] // patch) * vision.scale_pix_shuffle ** 2)

            def max_input_length(count):
                return max(self.input_ids(prompt, count, row["has_audio"])[0].shape[1]
                           for prompt in self.prompts_by_video[row["video_id"]])

            frames = choose_frame_budget(
                available, frame_tokens, int(audio_tokens) if row["has_audio"] else 0,
                row["has_audio"], self.context_limit, max_input_length,
            )
            if frames != available:
                images, actual = decode(frames)
                if actual != frames:
                    raise RuntimeError("Uniform video decoder returned an unexpected frame count")
                print(f"Context budget: {row['video_id']} uses {frames}/{available} frames with full audio", flush=True)
            return dict(
                images=images.to(device=self.device, dtype=self.dtype),
                audios=dict(
                    audios=features.unsqueeze(0).to(device=self.device, dtype=self.dtype),
                    lengths=torch.tensor([features.shape[0]], dtype=torch.long, device=self.device),
                    lengths_for_llm=torch.tensor([audio_tokens], dtype=torch.long, device=self.device),
                ),
                has_audio=row["has_audio"], video_frames=frames, frame_tokens=frame_tokens,
                audio_tokens=int(audio_tokens) if row["has_audio"] else 0,
                audio_frames=int(features.shape[0]) if row["has_audio"] else 0,
                audio_chunks=1 if row["has_audio"] else 0,
            )

        def answer(self, question, media):
            from vita.constants import AUDIO_TOKEN_INDEX, IMAGE_TOKEN_INDEX
            from vita.conversation import SeparatorStyle
            from vita.util.mm_utils import KeywordsStoppingCriteria

            ids, conversation = self.input_ids(question, media["video_frames"], media["has_audio"])
            if int((ids == IMAGE_TOKEN_INDEX).sum().item()) != media["video_frames"]:
                raise RuntimeError("Incorrect video marker count")
            if int((ids == AUDIO_TOKEN_INDEX).sum().item()) != int(media["has_audio"]):
                raise RuntimeError("Audio marker differs from source audio availability")
            ids = ids.to(self.device)
            stop = conversation.sep2 if conversation.sep_style == SeparatorStyle.TWO else conversation.sep
            prefill = []

            def guard(module, positional, keywords):
                embeddings = keywords.get("inputs_embeds")
                if embeddings is not None and not prefill:
                    prefill.append(int(embeddings.shape[1]))
                    if prefill[0] > self.context_limit:
                        raise RuntimeError(f"Expanded input {prefill[0]} exceeds checkpoint input budget {self.context_limit}")

            hook = self.model.get_model().register_forward_pre_hook(guard, with_kwargs=True)
            try:
                with torch.inference_mode():
                    generated = self.model.generate(
                        inputs=ids, attention_mask=torch.ones_like(ids), images=media["images"], audios=media["audios"],
                        do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                        stopping_criteria=[KeywordsStoppingCriteria([stop], self.tokenizer, ids[:, :0])],
                        shared_v_pid_stride=None, return_dict_in_generate=False, output_scores=False,
                    )
            finally:
                hook.remove()
            if not prefill:
                raise RuntimeError("Expanded VITA input was not observed")
            raw = self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            return raw.removesuffix(stop).strip() if stop else raw, prefill[0]

    return VitaNextQA()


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
            print("Loading VITA-1.5 on", torch.cuda.get_device_name(0), f"free={free} MiB", flush=True)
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
                        media = model.prepare_media(row)
                        last_video = row["video_id"]
                    print(f"[{len(results)+1}/{len(rows)}] {sid} {row['question_type']}: "
                          f"{media['video_frames']} frames, {media['audio_tokens']} audio tokens", flush=True)
                    raw, input_tokens = model.answer(row["prompt"], media)
                    record = {key: row[key] for key in ("sample_id", "dataset", "split", "video_id", "question_id",
                                                        "question_type", "task_group")}
                    record.update(condition=CONDITION, raw_output=raw, has_audio=row["has_audio"],
                                  source_video_has_audio=row["has_audio"], video_frames=media["video_frames"],
                                  audio_chunks=media["audio_chunks"], input_tokens=input_tokens,
                                  audio_tokens=media["audio_tokens"], audio_frames=media["audio_frames"],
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
    parser.add_argument("--model", type=Path, default=VITA_ROOT / "models/VITA-1.5")
    parser.add_argument("--source", type=Path, default=VITA_ROOT / "code/VITA-main")
    parser.add_argument("--vision", type=Path, default=VITA_ROOT / "models/InternViT-300M-448px")
    parser.add_argument("--audio", type=Path, default=VITA_ROOT / "models/VITA-1.5/audio-encoder-Qwen2-7B-1107-weight-base-11wh-tunning")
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
                    out_dir="outputs/nextqa/vita15_baseline")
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
