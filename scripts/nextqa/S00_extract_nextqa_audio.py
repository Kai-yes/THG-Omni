#!/usr/bin/env python3
import argparse
import json
import subprocess
from pathlib import Path


def load_rows(path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    for key in ("samples", "rows", "items", "manifest"):
        if isinstance(data.get(key), list):
            return data[key]
    raise RuntimeError("Cannot locate manifest rows.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "outputs/nextqa/s00_frozen_manifest/"
            "nextqa_test_8564.json"
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(
            "outputs/nextqa/s00_audio_cache_16k_mono"
        ),
    )
    args = parser.parse_args()

    rows = load_rows(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    videos = {}
    for row in rows:
        raw = (
            row.get("video_path")
            or row.get("resolved_video_path")
            or row.get("video")
        )
        if not raw:
            raise RuntimeError("Manifest row has no video path.")
        video = Path(raw).resolve()
        if not video.is_file():
            raise FileNotFoundError(video)
        videos[str(video)] = video

    report = []
    total = len(videos)

    for index, video in enumerate(videos.values(), 1):
        wav = args.output_dir / f"{video.stem}.wav"

        if wav.is_file() and wav.stat().st_size > 44:
            status = "cached"
        else:
            temporary = wav.with_name(wav.stem + ".tmp.wav")
            temporary.unlink(missing_ok=True)

            command = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel", "error",
                "-y",
                "-i", str(video),
                "-map", "0:a:0",
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                str(temporary),
            ]

            try:
                completed = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=180,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                completed = None

            if (
                completed is not None
                and completed.returncode == 0
                and temporary.is_file()
                and temporary.stat().st_size > 44
            ):
                temporary.replace(wav)
                status = "extracted"
            else:
                temporary.unlink(missing_ok=True)
                status = "no_audio_or_failed"

        report.append({
            "video_path": str(video),
            "audio_path": str(wav) if wav.is_file() else None,
            "status": status,
        })

        print(
            f"[{index:04d}/{total:04d}] "
            f"{video.name} -> {status}",
            flush=True,
        )

    report_path = args.output_dir / "extraction_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    counts = {}
    for row in report:
        counts[row["status"]] = counts.get(row["status"], 0) + 1

    print("COMPLETE:", report_path)
    print("COUNTS:", counts)


if __name__ == "__main__":
    main()
