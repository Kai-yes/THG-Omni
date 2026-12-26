#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
S31N — Frozen epoch-1 graph-utilization evaluation.

The same frozen S31L epoch-1 adapter is evaluated under:
1. epoch1_graph: video/audio/question/options + graph
2. epoch1_no_graph: video/audio/question/options only

The frozen S26 inputs and the original S27 inference implementation
are reused without accessing targets during inference.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import S27_run_frozen_finegrained_graph_qa_inference as s27


ROOT = _thg.ROOT

DEFAULT_ADAPTER = (
    ROOT
    / "outputs/training/"
      "s31l_positive_graph_sft_lora_v1/"
      "best_adapter_epoch_01"
)

DEFAULT_FREEZE_RECORD = (
    ROOT
    / "outputs/training/"
      "s31l_positive_graph_sft_lora_v1/"
      "s31l_epoch01_frozen_for_evaluation.json"
)

DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "outputs/training/"
      "s31n_epoch1_graph_utilization_v1"
)

VALID_CONDITIONS = (
    "epoch1_graph",
    "epoch1_no_graph",
)

EXPECTED_CONFIG_SHA256 = (
    "e11b281e21e1f75f390ced0a2a92f1c"
    "7279f4cc5e9230105d53448fe12e60e57"
)

EXPECTED_ADAPTER_SHA256 = (
    "6070f83b84a20e564e7bff89206851ac"
    "25678d086c9d31e719f78525cd5dbccb"
)


def adapter_for_condition(args):
    if args.condition not in VALID_CONDITIONS:
        raise RuntimeError(
            f"Unsupported S31N condition: {args.condition}"
        )
    return args.adapter_path


def verify_adapter(args, adapter_path):
    if adapter_path is None:
        raise RuntimeError("S31N requires the frozen epoch-1 adapter")

    config_path = adapter_path / "adapter_config.json"
    weight_path = adapter_path / "adapter_model.safetensors"

    s27.require_file(config_path)
    s27.require_file(weight_path)
    s27.require_file(args.freeze_record)

    s27.verify_hash(
        config_path,
        EXPECTED_CONFIG_SHA256,
    )
    s27.verify_hash(
        weight_path,
        EXPECTED_ADAPTER_SHA256,
    )

    record = json.loads(
        args.freeze_record.read_text(encoding="utf-8")
    )

    if record.get("status") != "FROZEN":
        raise RuntimeError("Epoch-1 freeze status is not FROZEN")

    if record.get("selected_epoch") != 1:
        raise RuntimeError("Freeze record does not select epoch 1")

    if record.get("final_test_used_for_selection") is not False:
        raise RuntimeError("Final test was used for checkpoint selection")

    if (
        record.get("benchmark_ground_truth_used_for_selection")
        is not False
    ):
        raise RuntimeError(
            "Benchmark ground truth was used for checkpoint selection"
        )

    recorded = record.get("files", {})
    if recorded.get("adapter_config.json") != EXPECTED_CONFIG_SHA256:
        raise RuntimeError("Frozen config hash mismatch")

    if (
        recorded.get("adapter_model.safetensors")
        != EXPECTED_ADAPTER_SHA256
    ):
        raise RuntimeError("Frozen adapter hash mismatch")



AUDIO_CACHE = (
    ROOT
    / "outputs/training/"
      "s31n_epoch1_graph_utilization_v1/"
      "audio_cache"
)


def cached_audio(video_path):
    """Extract a stable 16-kHz mono WAV for reliable audio loading."""
    video_path = Path(video_path)

    probe = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    if probe.returncode != 0 or not probe.stdout.strip():
        return None

    key = hashlib.sha256(
        str(video_path.resolve()).encode("utf-8")
    ).hexdigest()[:24]

    AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    output = AUDIO_CACHE / f"{key}.wav"

    if output.is_file() and output.stat().st_size > 44:
        return output

    temporary = AUDIO_CACHE / f"{key}.{os.getpid()}.tmp.wav"

    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel", "error",
            "-y",
            "-i", str(video_path),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(temporary),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )

    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Audio extraction failed for {video_path}: "
            f"{result.stderr[-500:]}"
        )

    if not temporary.is_file() or temporary.stat().st_size <= 44:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Extracted audio is empty: {video_path}"
        )

    # Another parallel condition may have created the same cache entry.
    if output.is_file():
        temporary.unlink(missing_ok=True)
    else:
        temporary.replace(output)

    return output


def build_messages(sample):
    video_path = Path(sample["video_path"])
    audio_path = cached_audio(video_path)

    content = [
        {
            "type": "video",
            "video": str(video_path),
            "fps": s27.s16.VIDEO_FPS,
            "min_pixels": s27.s16.VIDEO_MIN_PIXELS,
            "max_pixels": s27.s16.VIDEO_MAX_PIXELS,
        }
    ]

    if audio_path is not None:
        content.append({
            "type": "audio",
            "audio": str(audio_path),
        })

    content.append({
        "type": "text",
        "text": s27.s16.build_user_text(
            sample,
            sample["graph_text"],
        ),
    })

    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": s27.s16.SYSTEM_PROMPT,
                }
            ],
        },
        {
            "role": "user",
            "content": content,
        },
    ]

    return messages, audio_path is not None


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=VALID_CONDITIONS,
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=s27.DEFAULT_MODEL_PATH,
    )
    parser.add_argument(
        "--s26_path",
        type=Path,
        default=s27.DEFAULT_S26_PATH,
    )
    parser.add_argument(
        "--s26_protocol",
        type=Path,
        default=s27.DEFAULT_S26_PROTOCOL,
    )
    parser.add_argument(
        "--adapter_path",
        type=Path,
        default=DEFAULT_ADAPTER,
    )
    parser.add_argument(
        "--freeze_record",
        type=Path,
        default=DEFAULT_FREEZE_RECORD,
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--output_path",
        type=Path,
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--max_samples",
        type=int,
    )
    parser.add_argument(
        "--preflight_only",
        action="store_true",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Patch only condition routing. All frozen S26 loading,
    # message construction, generation, and auditing remain in S27.
    s27.VALID_CONDITIONS = VALID_CONDITIONS
    s27.GRAPH_CONDITIONS = {"epoch1_graph"}
    s27.adapter_for_condition = adapter_for_condition
    s27.verify_adapter = verify_adapter
    s27.build_messages = build_messages

    s27.main(args)


if __name__ == "__main__":
    main()
