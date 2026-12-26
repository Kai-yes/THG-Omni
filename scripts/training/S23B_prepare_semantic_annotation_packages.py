#!/usr/bin/env python3
"""Prepare video-level semantic annotation packages for fine-grained Graph-SFT.

The script never reads original answers, solutions, options, predictions, or
correctness. It creates one package per unique video and renders an eight-view
contact sheet with stable track labels. No model inference is performed.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = _thg.ROOT
S23A = ROOT / "outputs/training/s23a_deterministic_graph_qa_v1"
ALL_SAMPLES = ROOT / "outputs/sample_lists/all_samples.json"
FULL_NODES = ROOT / "outputs/video_scene_graph/full_nodes"
S18 = ROOT / "outputs/intentbench/s18_frozen_manifest/intentbench_s18_inference_safe_2689.json"
TEST_GRAPHS = ROOT / "outputs/intentbench/s19_scene_graph_v1/graphs"
OUTPUT = ROOT / "outputs/training/s23b_semantic_annotation_packages_v1"

FORBIDDEN_OUTPUT_KEYS = {
    "answer", "answers", "solution", "solutions", "options", "choices",
    "prediction", "predictions", "correctness", "clean_list", "final_answer",
}

ANNOTATION_SCHEMA = {
    "video_summary": "one short factual sentence",
    "people": [
        {
            "node_id": "track label shown in the contact sheet",
            "visible_attributes": ["directly visible, non-sensitive attributes"],
            "emotion_segments": [
                {
                    "start_ratio": "number in [0,1]",
                    "end_ratio": "number in [0,1]",
                    "emotion": "observable affect label or uncertain",
                    "observable_cues": ["facial, vocal, posture, or action cue"],
                }
            ],
            "action_segments": [
                {
                    "start_ratio": "number in [0,1]",
                    "end_ratio": "number in [0,1]",
                    "action": "visible or audible action",
                    "object_or_person": "node id, visible object, or none",
                    "observable_cues": ["direct evidence"],
                }
            ],
        }
    ],
    "interactions": [
        {
            "subject": "node id",
            "relation": "observable interaction",
            "object": "node id or visible object",
            "start_ratio": "number in [0,1]",
            "end_ratio": "number in [0,1]",
            "observable_cues": ["direct evidence"],
        }
    ],
    "intent_hypotheses": [
        {
            "person": "node id",
            "intent": "conservative intent description or uncertain",
            "confidence": "high, medium, or low",
            "start_ratio": "number in [0,1]",
            "end_ratio": "number in [0,1]",
            "supporting_observations": ["visible or audible evidence"],
        }
    ],
}

PROMPT = """You are annotating a social video for fine-grained, evidence-grounded video reasoning.

Inputs include the original video and a contact sheet whose boxes carry stable scene-graph node IDs. Watch the complete video, including audio. Return one JSON object following the supplied schema.

Rules:
1. Describe only evidence observable in the video or audio.
2. Use the contact-sheet node IDs. Do not invent a person ID.
3. Express all temporal boundaries as ratios from 0.0 (start) to 1.0 (end).
4. Record emotion changes as separate segments. Use "uncertain" when cues are insufficient.
5. Visible attributes must be non-sensitive and directly visible, such as clothing or approximate screen position. Do not infer race, religion, health, or identity.
6. Actions and interactions require direct evidence. Do not convert proximity alone into a social relation.
7. Intent is a hypothesis. It must cite supporting observations and include confidence. Use "uncertain" if evidence is weak.
8. Do not answer any pre-existing benchmark question. Do not output multiple-choice letters.
9. Output JSON only.
"""


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_path(value):
    if not value:
        return None
    path = Path(str(value))
    return path if path.exists() else None


def source_video_index(path: Path):
    # Only identity and video-path fields are accessed.
    rows = json.loads(path.read_text(encoding="utf-8"))
    index = {}
    for row in rows:
        sid = str(row.get("sample_id", "")).strip()
        raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
        values = [row.get("video_path"), row.get("relative_video_path"), raw.get("video"), raw.get("path")]
        chosen = next((safe_path(v) for v in values if v), None)
        if sid and chosen:
            index[sid] = chosen.resolve()
    return index


def extract_nodes(data):
    nodes = data.get("nodes")
    if not isinstance(nodes, list):
        graph = data.get("scene_graph")
        nodes = graph.get("nodes") if isinstance(graph, dict) else []
    return [n for n in nodes if isinstance(n, dict) and n.get("node_type") == "person"]


def trajectory_score(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        nodes = extract_nodes(data)
        lengths = [len(n.get("trajectory", [])) for n in nodes if isinstance(n.get("trajectory"), list)]
        return (sum(x > 0 for x in lengths), sum(lengths), len(nodes))
    except Exception:
        return (-1, -1, -1)


def choose_best(paths):
    candidates = [p for p in paths if p.exists()]
    return max(candidates, key=trajectory_score) if candidates else None


def stable_job_id(split, video_key):
    value = f"S23B_V1|{split}|{video_key}".encode("utf-8")
    return "sem_" + hashlib.sha256(value).hexdigest()[:20]


def training_jobs(args):
    video_paths = source_video_index(args.all_samples)
    grouped = defaultdict(lambda: {"sample_ids": set(), "splits": set()})
    for split_name, filename in (("train", "s23a_train.jsonl"), ("development", "s23a_development.jsonl")):
        for row in load_jsonl(args.s23a_root / filename):
            key = str(row["video_key"])
            grouped[key]["sample_ids"].add(str(row["source_sample_id"]))
            grouped[key]["splits"].add(split_name)

    jobs = []
    for key, info in grouped.items():
        if len(info["splits"]) != 1:
            raise RuntimeError(f"Video appears in multiple S23A splits: {key}")
        split = next(iter(info["splits"]))
        sample_ids = sorted(info["sample_ids"])
        track = choose_best([args.full_nodes / f"{sid}_nodes.json" for sid in sample_ids])
        video = next((video_paths[sid] for sid in sample_ids if sid in video_paths), None)
        jobs.append(make_job(split, key, sample_ids, video, track, "training_sources"))
    return jobs


def test_jobs(args):
    # Only identity/source/video-path fields are accessed from the frozen manifest.
    rows = json.loads(args.s18_manifest.read_text(encoding="utf-8"))
    grouped = defaultdict(lambda: {"sample_ids": [], "paths": []})
    for row in rows:
        sid = str(row.get("sample_id", "")).strip()
        video = safe_path(row.get("video_path"))
        if not sid or not video:
            continue
        key = video.name
        grouped[key]["sample_ids"].append(sid)
        grouped[key]["paths"].append(video.resolve())

    jobs = []
    for key, info in grouped.items():
        sample_ids = sorted(set(info["sample_ids"]))
        track = choose_best([args.test_graphs / f"{sid}.json" for sid in sample_ids])
        # The known deterministic-OOM sample has no graph and is omitted here.
        if track is None:
            continue
        jobs.append(make_job("final_test", key, sample_ids, info["paths"][0], track, "intentbench_held_out"))
    return jobs


def make_job(split, video_key, sample_ids, video, track, source_group):
    return {
        "annotation_job_id": stable_job_id(split, video_key),
        "split": split,
        "source_group": source_group,
        "video_key": video_key,
        "source_sample_ids": sample_ids,
        "video_path": str(video) if video else None,
        "track_path": str(track.resolve()) if track else None,
        "contact_sheet_path": None,
        "track_nodes": [],
        "annotation_prompt": PROMPT,
        "required_output_schema": ANNOTATION_SCHEMA,
        "scientific_integrity": {
            "original_question_used": False,
            "original_answer_used": False,
            "solution_used": False,
            "options_used": False,
            "prediction_used": False,
            "correctness_used": False,
            "test_annotation_used_for_training": False,
        },
    }


def observation_map(nodes):
    result = {}
    for node in nodes:
        node_id = str(node.get("node_id", "")).strip()
        trajectory = node.get("trajectory")
        if not node_id or not isinstance(trajectory, list):
            continue
        obs = {}
        for item in trajectory:
            if not isinstance(item, dict) or not isinstance(item.get("frame"), int):
                continue
            bbox = item.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                obs[int(item["frame"])] = bbox
        if obs:
            result[node_id] = obs
    return result


def closest_box(frame_index, observations):
    if not observations:
        return None
    key = min(observations, key=lambda x: abs(x - frame_index))
    return observations[key]


def render_contact_sheet(job, output_root: Path):
    try:
        import cv2
        import numpy as np
    except ImportError:
        return "missing_opencv_or_numpy"
    video = safe_path(job["video_path"])
    track = safe_path(job["track_path"])
    if video is None or track is None:
        return "missing_input"
    try:
        track_data = json.loads(track.read_text(encoding="utf-8"))
        nodes = extract_nodes(track_data)
        tracks = observation_map(nodes)
        if not tracks:
            return "no_person_trajectory"

        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return "video_decode_failed"

        source_frames = [frame for obs in tracks.values() for frame in obs]
        track_max = max(source_frames) if source_frames else total - 1
        ratios = np.linspace(0.05, 0.95, 8)
        panels = []
        for ratio in ratios:
            raw_index = min(total - 1, max(0, round(float(ratio) * (total - 1))))
            track_index = min(track_max, max(0, round(float(ratio) * track_max)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, raw_index)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            # Stored boxes normally use the same resolution. If not, scale from video_meta.
            meta = track_data.get("video_meta") if isinstance(track_data.get("video_meta"), dict) else {}
            source_w = float(meta.get("width", w) or w)
            source_h = float(meta.get("height", h) or h)
            sx, sy = w / source_w, h / source_h
            for node_id, observations in sorted(tracks.items()):
                box = closest_box(track_index, observations)
                if box is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                x1, x2 = int(round(x1 * sx)), int(round(x2 * sx))
                y1, y2 = int(round(y1 * sy)), int(round(y2 * sy))
                x1, x2 = sorted((max(0, min(w - 1, x1)), max(0, min(w - 1, x2))))
                y1, y2 = sorted((max(0, min(h - 1, y1)), max(0, min(h - 1, y2))))
                color_seed = int(hashlib.sha256(node_id.encode()).hexdigest()[:6], 16)
                color = (64 + color_seed % 160, 64 + (color_seed >> 8) % 160, 64 + (color_seed >> 16) % 160)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, node_id, (x1, max(24, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.75, color, 2, cv2.LINE_AA)
            cv2.putText(frame, f"t={ratio:.2f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (255, 255, 255), 2, cv2.LINE_AA)
            target_w = 480
            target_h = max(1, round(h * target_w / w))
            panels.append(cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA))
        cap.release()
        if not panels:
            return "no_frames_rendered"
        while len(panels) < 8:
            panels.append(panels[-1].copy())
        sheet = np.vstack([np.hstack(panels[:4]), np.hstack(panels[4:8])])
        split_dir = output_root / "contact_sheets" / job["split"]
        split_dir.mkdir(parents=True, exist_ok=True)
        path = split_dir / f"{job['annotation_job_id']}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            return "image_write_failed"
        job["contact_sheet_path"] = str(path.resolve())
        job["track_nodes"] = sorted(tracks)
        return "ok"
    except Exception as exc:
        return "error_" + type(exc).__name__


def forbidden_locations(value, location="$", output=None):
    output = [] if output is None else output
    if isinstance(value, dict):
        for key, child in value.items():
            child_location = f"{location}.{key}"
            if str(key).lower() in FORBIDDEN_OUTPUT_KEYS:
                output.append(child_location)
            forbidden_locations(child, child_location, output)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            forbidden_locations(child, f"{location}[{index}]", output)
    return output


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = training_jobs(args) + test_jobs(args)
    jobs.sort(key=lambda x: (x["split"], x["video_key"]))
    if args.smoke_all_splits:
        selected = []
        for split in ("train", "development", "final_test"):
            candidate = next((x for x in jobs if x["split"] == split), None)
            if candidate is not None:
                selected.append(candidate)
        jobs = selected

    statuses = Counter()
    for index, job in enumerate(jobs, 1):
        status = render_contact_sheet(job, args.output_dir)
        job["package_status"] = status
        statuses[status] += 1
        if index % 100 == 0 or index == len(jobs):
            print(f"[{index}/{len(jobs)}] packages prepared")

    usable = [x for x in jobs if x["package_status"] == "ok"]
    split_counts = Counter(x["split"] for x in usable)
    split_videos = defaultdict(set)
    for job in usable:
        split_videos[job["split"]].add(job["video_key"])
    train_dev_overlap = split_videos["train"] & split_videos["development"]
    train_test_overlap = (split_videos["train"] | split_videos["development"]) & split_videos["final_test"]
    forbidden = forbidden_locations(usable)
    ids = [x["annotation_job_id"] for x in usable]
    checks = {
        "jobs_nonempty": bool(usable),
        "job_ids_unique": len(ids) == len(set(ids)),
        "train_development_video_disjoint": not train_dev_overlap,
        "training_test_video_disjoint": not train_test_overlap,
        "no_forbidden_output_fields": not forbidden,
        "all_video_paths_exist": all(Path(x["video_path"]).exists() for x in usable),
        "all_track_paths_exist": all(Path(x["track_path"]).exists() for x in usable),
        "all_contact_sheets_exist": all(Path(x["contact_sheet_path"]).exists() for x in usable),
    }

    for split in ("train", "development", "final_test"):
        write_jsonl(args.output_dir / f"s23b_{split}_annotation_manifest.jsonl",
                    [x for x in usable if x["split"] == split])
    write_jsonl(args.output_dir / "s23b_package_errors.jsonl",
                [x for x in jobs if x["package_status"] != "ok"])

    summary = {
        "schema_version": "s23b.semantic_annotation_package.v1",
        "checks": checks,
        "requested_jobs": len(jobs),
        "usable_jobs": len(usable),
        "status_counts": dict(statuses),
        "usable_split_counts": dict(split_counts),
        "usable_video_counts": {k: len(v) for k, v in split_videos.items()},
        "train_development_overlap": sorted(train_dev_overlap),
        "training_test_overlap": sorted(train_test_overlap),
        "forbidden_locations": forbidden[:20],
        "scientific_integrity": {
            "original_question_used": False,
            "original_answer_used": False,
            "solution_used": False,
            "options_used": False,
            "prediction_used": False,
            "correctness_used": False,
            "labels_generated": False,
        },
    }
    (args.output_dir / "s23b_package_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("=" * 108)
    print("S23B — SEMANTIC ANNOTATION PACKAGES")
    print("=" * 108)
    print("Requested jobs:", len(jobs))
    print("Usable jobs:", len(usable))
    print("Status counts:", dict(statuses))
    print("Split counts:", dict(split_counts))
    print("Train/dev overlap:", len(train_dev_overlap))
    print("Training/test overlap:", len(train_test_overlap))
    print("Labels generated: NO")
    print("GT / solution / options / predictions used: NO")
    print("Output:", args.output_dir.resolve())
    passed = all(checks.values())
    print("FINAL_AUDIT:", "PASS" if passed else "FAIL")
    if not passed:
        print("Failed checks:", [k for k, v in checks.items() if not v])
        raise SystemExit(1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s23a_root", type=Path, default=S23A)
    parser.add_argument("--all_samples", type=Path, default=ALL_SAMPLES)
    parser.add_argument("--full_nodes", type=Path, default=FULL_NODES)
    parser.add_argument("--s18_manifest", type=Path, default=S18)
    parser.add_argument("--test_graphs", type=Path, default=TEST_GRAPHS)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    parser.add_argument("--smoke_all_splits", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
