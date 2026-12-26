#!/usr/bin/env python3
"""S31C: build a deterministic fixed-window video annotation manifest.

No model is loaded. No benchmark questions, options, answers, predictions, or
semantic pseudo-annotations are read. S23B supplies only development video
paths, contact sheets, candidate track nodes, and stable task identifiers.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from pathlib import Path
from typing import Any

from decord import VideoReader, cpu


ROOT = _thg.ROOT
PACKAGE_ROOT = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"
OUTPUT_ROOT = ROOT / "outputs/training/s31c_fixed_window_manifest_v1"
DEFAULT_WINDOW_SECONDS = 6.0
DEFAULT_STRIDE_SECONDS = 3.0
DEFAULT_SAMPLE_FPS = 2.0
EPSILON = 1e-8


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"Non-object at {path}:{line_number}")
            rows.append(value)
    return rows


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(*parts: object) -> str:
    text = "|".join(str(item) for item in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dataset_for_job(job: dict) -> str:
    found = set()
    for source_id in job.get("source_sample_ids", []):
        value = str(source_id).lower()
        if value.startswith("social_iq") or value.startswith("social-iq"):
            found.add("social_iq")
        elif value.startswith("mer24"):
            found.add("mer24")
    if len(found) != 1:
        raise RuntimeError(
            f"Cannot infer one dataset for {job.get('annotation_job_id')}: "
            f"{sorted(found)}"
        )
    return next(iter(found))


def node_id_from_item(item: Any) -> str | None:
    if isinstance(item, str):
        value = item.strip()
        return value or None
    if isinstance(item, dict):
        for key in ("visual_node_id", "node_id", "id"):
            value = str(item.get(key, "")).strip()
            if value:
                return value
    return None


def candidate_nodes(job: dict) -> list[str]:
    result = []
    for item in job.get("track_nodes", []):
        node_id = node_id_from_item(item)
        if node_id and node_id not in result:
            result.append(node_id)
    return result


def job_is_eligible(job: dict) -> bool:
    if str(job.get("package_status", "")).lower() != "ok":
        return False
    if not str(job.get("annotation_job_id", "")).strip():
        return False
    if not Path(str(job.get("video_path", ""))).is_file():
        return False
    if not Path(str(job.get("contact_sheet_path", ""))).is_file():
        return False
    if not candidate_nodes(job):
        return False
    try:
        dataset_for_job(job)
    except RuntimeError:
        return False
    return True


def select_jobs(rows: list[dict], count: int) -> list[dict]:
    grouped: dict[str, list[dict]] = {"social_iq": [], "mer24": []}
    for job in rows:
        if job_is_eligible(job):
            grouped[dataset_for_job(job)].append(job)
    for dataset, jobs in grouped.items():
        jobs.sort(
            key=lambda job: stable_key(
                "S31B", dataset, job["annotation_job_id"]
            )
        )
    selected, offsets = [], Counter()
    while len(selected) < count:
        progressed = False
        for dataset in ("social_iq", "mer24"):
            index = offsets[dataset]
            if index < len(grouped[dataset]) and len(selected) < count:
                selected.append(grouped[dataset][index])
                offsets[dataset] += 1
                progressed = True
        if not progressed:
            break
    if len(selected) != count:
        raise RuntimeError(f"Requested {count} videos, selected {len(selected)}")
    return selected


def video_metadata(path: Path) -> dict:
    reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    total_frames = len(reader)
    fps = float(reader.get_avg_fps())
    if total_frames <= 0 or not math.isfinite(fps) or fps <= 0:
        raise RuntimeError(f"Invalid video metadata: {path}")
    duration = total_frames / fps
    return {
        "total_frames": total_frames,
        "fps": fps,
        "duration_seconds": duration,
    }


def window_bounds(
    duration: float,
    window_seconds: float,
    stride_seconds: float,
) -> list[tuple[float, float]]:
    if duration <= window_seconds + EPSILON:
        return [(0.0, duration)]
    bounds = []
    start = 0.0
    while start < duration - EPSILON:
        end = min(start + window_seconds, duration)
        bounds.append((start, end))
        if end >= duration - EPSILON:
            break
        start += stride_seconds
    return bounds


def sample_indices(
    start: float,
    end: float,
    fps: float,
    total_frames: int,
    sample_fps: float,
) -> tuple[list[int], list[float]]:
    step = 1.0 / sample_fps
    times, current = [], start
    while current < end - EPSILON:
        times.append(current)
        current += step
    if not times:
        times = [start]
    indices, kept_times = [], []
    for timestamp in times:
        index = min(total_frames - 1, max(0, int(round(timestamp * fps))))
        if index not in indices:
            indices.append(index)
            kept_times.append(index / fps)
    return indices, kept_times


def build_segments(job: dict, args: argparse.Namespace) -> tuple[list[dict], dict]:
    path = Path(str(job["video_path"]))
    metadata = video_metadata(path)
    bounds = window_bounds(
        metadata["duration_seconds"],
        args.window_seconds,
        args.stride_seconds,
    )
    segments = []
    for index, (start, end) in enumerate(bounds):
        sampled_indices, sampled_times = sample_indices(
            start,
            end,
            metadata["fps"],
            metadata["total_frames"],
            args.sample_fps,
        )
        start_frame = min(
            metadata["total_frames"] - 1,
            max(0, int(math.floor(start * metadata["fps"]))),
        )
        end_frame = min(
            metadata["total_frames"] - 1,
            max(start_frame, int(math.ceil(end * metadata["fps"])) - 1),
        )
        duration = metadata["duration_seconds"]
        segment_id = f"{job['annotation_job_id']}:seg_{index:04d}"
        segments.append({
            "segment_id": segment_id,
            "segment_index": index,
            "annotation_job_id": job["annotation_job_id"],
            "dataset": dataset_for_job(job),
            "video_key": job.get("video_key"),
            "video_path": str(path),
            "contact_sheet_path": str(job["contact_sheet_path"]),
            "candidate_node_ids": candidate_nodes(job),
            "start_seconds": round(start, 6),
            "end_seconds": round(end, 6),
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_ratio": round(start / duration, 8),
            "end_ratio": round(end / duration, 8),
            "sample_fps": args.sample_fps,
            "sampled_frame_indices": sampled_indices,
            "sampled_frame_seconds": [round(value, 6) for value in sampled_times],
            "semantic_annotation": None,
            "human_review_status": "not_started",
        })
    return segments, metadata


def audit_video_segments(segments: list[dict], duration: float) -> list[str]:
    errors = []
    if not segments:
        return ["no_segments"]
    if abs(float(segments[0]["start_seconds"])) > 1e-6:
        errors.append("does_not_start_at_zero")
    if abs(float(segments[-1]["end_seconds"]) - duration) > 1e-5:
        errors.append("does_not_reach_video_end")
    previous_start = -1.0
    previous_end = 0.0
    for index, segment in enumerate(segments):
        start = float(segment["start_seconds"])
        end = float(segment["end_seconds"])
        if start < previous_start - EPSILON:
            errors.append(f"segment_{index}_start_not_monotonic")
        if start > previous_end + 1e-6:
            errors.append(f"segment_{index}_coverage_gap")
        if end <= start:
            errors.append(f"segment_{index}_nonpositive_duration")
        if not segment["sampled_frame_indices"]:
            errors.append(f"segment_{index}_no_sampled_frames")
        previous_start, previous_end = start, max(previous_end, end)
    return sorted(set(errors))


def main(args: argparse.Namespace) -> None:
    manifest = (
        args.package_root / "s23b_development_annotation_manifest.jsonl"
    )
    jobs = select_jobs(load_jsonl(manifest), args.max_videos)
    all_segments, video_records, errors = [], [], {}
    for job in jobs:
        segments, metadata = build_segments(job, args)
        job_errors = audit_video_segments(
            segments, metadata["duration_seconds"]
        )
        if job_errors:
            errors[str(job["annotation_job_id"])] = job_errors
        all_segments.extend(segments)
        video_records.append({
            "annotation_job_id": job["annotation_job_id"],
            "dataset": dataset_for_job(job),
            "video_key": job.get("video_key"),
            "video_path": job["video_path"],
            "fps": metadata["fps"],
            "total_frames": metadata["total_frames"],
            "duration_seconds": metadata["duration_seconds"],
            "segment_count": len(segments),
        })
    output_dir = args.output_root / f"pilot_{args.max_videos}"
    segment_path = output_dir / "s31c_segment_manifest.jsonl"
    protocol_path = output_dir / "s31c_protocol_and_freeze.json"
    atomic_jsonl(segment_path, all_segments)
    protocol = {
        "stage": "S31C",
        "status": "PASS" if not errors else "FAIL",
        "split": "development",
        "window_seconds": args.window_seconds,
        "stride_seconds": args.stride_seconds,
        "temporal_overlap_fraction": (
            1.0 - args.stride_seconds / args.window_seconds
        ),
        "sample_fps": args.sample_fps,
        "selected_videos": video_records,
        "selection_rule": "same alternating S31B development pilot rule",
        "segment_count": len(all_segments),
        "segment_manifest": str(segment_path),
        "segment_manifest_sha256": sha256(segment_path),
        "coverage_errors": errors,
        "model_loaded": False,
        "s23c_s23e_s29_semantic_outputs_read": False,
        "benchmark_questions_options_answers_solutions_predictions_read": False,
        "final_test_loaded": False,
        "python": platform.python_version(),
    }
    atomic_json(protocol_path, protocol)
    print("S31C FIXED-WINDOW MANIFEST FINISHED")
    print("=" * 108)
    print("Videos:", len(jobs))
    print("Datasets:", dict(Counter(dataset_for_job(job) for job in jobs)))
    print("Segments:", len(all_segments))
    print("Segments per video:", {
        row["annotation_job_id"]: row["segment_count"] for row in video_records
    })
    print("Window/stride/sample FPS:", args.window_seconds, args.stride_seconds, args.sample_fps)
    print("Coverage errors:", errors)
    print("Model loaded: NO")
    print("Final test loaded: NO")
    print("Benchmark questions/options/answers read: NO")
    print("Output:", segment_path)
    print("SHA256:", protocol["segment_manifest_sha256"])
    print("FINAL_AUDIT:", protocol["status"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package_root", type=Path, default=PACKAGE_ROOT)
    parser.add_argument("--output_root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--max_videos", type=int, default=2)
    parser.add_argument("--window_seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--stride_seconds", type=float, default=DEFAULT_STRIDE_SECONDS)
    parser.add_argument("--sample_fps", type=float, default=DEFAULT_SAMPLE_FPS)
    args = parser.parse_args()
    if not 1 <= args.max_videos <= 20:
        parser.error("--max_videos must be between 1 and 20")
    if args.window_seconds <= 0 or args.stride_seconds <= 0 or args.sample_fps <= 0:
        parser.error("window, stride, and sample FPS must be positive")
    if args.stride_seconds > args.window_seconds:
        parser.error("stride cannot exceed window length because gaps are forbidden")
    return args


if __name__ == "__main__":
    main(parse_args())
