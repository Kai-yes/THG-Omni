#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Prepare answer-free NExT-QA packages for positive annotation."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = _thg.ROOT

S18 = (
    ROOT
    / "outputs/nextqa/"
      "s00_frozen_manifest/"
      "nextqa_smoke_8types.json"
)

S19_GRAPH_ROOT = (
    ROOT
    / "outputs/nextqa/"
      "s03_scene_graph_smoke_8/graphs"
)

OUTPUT = (
    ROOT
    / "outputs/nextqa/"
      "s04_positive_annotation_smoke_8"
)

FORBIDDEN = {
    "answer",
    "final_answer",
    "solution",
    "prediction",
    "correctness",
    "clean_list",
    "evaluation_metadata",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)
    return digest.hexdigest()


def stable(*parts):
    return hashlib.sha256(
        "|".join(map(str, parts)).encode("utf-8")
    ).hexdigest()


def canonical(path):
    return os.path.realpath(
        os.path.abspath(str(path))
    )


def recursive_forbidden(value):
    found = set()

    if isinstance(value, dict):
        for key, child in value.items():
            lower = str(key).lower()
            if lower in FORBIDDEN:
                found.add(lower)
            found |= recursive_forbidden(child)

    elif isinstance(value, list):
        for child in value:
            found |= recursive_forbidden(child)

    return found


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )

    temporary.replace(path)


def fit_frame(frame, width=320, height=180):
    canvas = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    source_height, source_width = frame.shape[:2]
    scale = min(
        width / source_width,
        height / source_height,
    )

    resized_width = max(
        1,
        int(round(source_width * scale)),
    )
    resized_height = max(
        1,
        int(round(source_height * scale)),
    )

    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )

    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    canvas[
        y:y + resized_height,
        x:x + resized_width,
    ] = resized

    return canvas


def make_contact_sheet(video_path, output_path):
    if output_path.is_file() and output_path.stat().st_size > 1000:
        return

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    try:
        total = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total <= 0:
            raise RuntimeError(
                f"Invalid frame count: {video_path}"
            )

        indices = np.linspace(
            0,
            total - 1,
            num=6,
            dtype=int,
        )

        frames = []
        for index in indices:
            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index),
            )
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(
                    f"Cannot read frame {index}: {video_path}"
                )
            frames.append(fit_frame(frame))

    finally:
        capture.release()

    top = np.concatenate(frames[:3], axis=1)
    bottom = np.concatenate(frames[3:], axis=1)
    sheet = np.concatenate([top, bottom], axis=0)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = output_path.with_name(
        output_path.stem + ".tmp.jpg"
    )

    if not cv2.imwrite(
        str(temporary),
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    ):
        raise RuntimeError(
            f"Cannot write contact sheet: {temporary}"
        )

    temporary.replace(output_path)


def prepare(args):
    test_rows = json.loads(
        args.s18.read_text(encoding="utf-8")
    )

    if not isinstance(test_rows, list):
        raise RuntimeError(
            "S18 safe manifest is not a list"
        )

    if len(test_rows) not in (8, 8564):
        raise RuntimeError(
            f"Expected 8 NExT-QA rows, got {len(test_rows)}"
        )

    if recursive_forbidden(test_rows):
        raise RuntimeError(
            "S18 safe manifest contains forbidden fields"
        )

    graph_paths = sorted(
        args.graph_root.glob(
            "NExTQA_test_*.json"
        )
    )

    if len(graph_paths) != len(test_rows):
        raise RuntimeError(
            f"Expected 8 graphs, got {len(graph_paths)}"
        )

    graph_by_sample = {}
    for graph_path in graph_paths:
        graph = json.loads(
            graph_path.read_text(encoding="utf-8")
        )

        forbidden = recursive_forbidden(graph)
        if forbidden:
            raise RuntimeError(
                f"{graph_path} contains forbidden fields: "
                f"{sorted(forbidden)}"
            )

        integrity = graph.get(
            "scientific_integrity",
            {},
        )
        if integrity.get("ground_truth_used") is not False:
            raise RuntimeError(
                f"Ground truth flag failed: {graph_path}"
            )

        sample_id = str(graph.get("sample_id"))
        if sample_id in graph_by_sample:
            raise RuntimeError(
                f"Duplicate graph sample ID: {sample_id}"
            )

        graph_by_sample[sample_id] = graph

    row_by_sample = {
        str(row["sample_id"]): row
        for row in test_rows
    }

    if len(row_by_sample) != len(test_rows):
        raise RuntimeError(
            "Duplicate S18 sample IDs"
        )

    eligible_ids = sorted(
        set(row_by_sample)
        & set(graph_by_sample)
    )

    if len(eligible_ids) != len(test_rows):
        raise RuntimeError(
            f"Expected 8 eligible rows, got {len(eligible_ids)}"
        )

    groups = defaultdict(list)

    for sample_id in eligible_ids:
        row = row_by_sample[sample_id]
        path = canonical(row["video_path"])

        if not Path(path).is_file():
            raise FileNotFoundError(path)

        groups[path].append(
            (
                row,
                graph_by_sample[sample_id],
            )
        )

    if len(groups) != (8 if len(test_rows) == 8 else 1000):
        raise RuntimeError(
            f"Expected 8 unique videos, got {len(groups)}"
        )

    contact_root = (
        args.output
        / "contact_sheets"
    )

    jobs = []

    for video_path in sorted(groups):
        members = groups[video_path]
        first_row = members[0][0]

        node_by_id = {}
        task_ids = set()
        sample_ids = []

        for row, graph in members:
            sample_ids.append(
                str(row["sample_id"])
            )
            task_ids.add(
                str(graph["grounding_task_id"])
            )

            scene_graph = graph.get(
                "scene_graph",
                {},
            )

            for node in scene_graph.get(
                "nodes",
                [],
            ):
                node_id = str(
                    node.get("node_id", "")
                ).strip()

                if not node_id:
                    continue

                node_by_id[node_id] = {
                    "node_id": node_id,
                    "visual_node_id": node_id,
                    "category": str(
                        node.get(
                            "semantic_category",
                            node.get(
                                "category",
                                "person",
                            ),
                        )
                    ),
                }

        if len(task_ids) != 1:
            raise RuntimeError(
                f"One video maps to multiple grounding tasks: "
                f"{video_path}"
            )

        source = str(
            first_row.get("source")
            or "nextqa"
        )

        video_id = str(
            first_row.get("video_id")
            or Path(video_path).stem
        )

        video_key = (
            "nextqa:"
            + source.lower()
            + ":"
            + video_id
        )

        annotation_job_id = (
            "nqt_"
            + stable(
                "S04",
                source,
                video_id,
                video_path,
            )[:24]
        )

        sheet_path = (
            contact_root
            / f"{annotation_job_id}.jpg"
        )

        contact_video_path = (
            ROOT
            / "outputs/nextqa/s03_video_2fps_test_1000"
            / f"{Path(video_path).stem}.mp4"
        )

        if not contact_video_path.is_file():
            raise FileNotFoundError(
                f"Missing 2-fps contact-sheet source: {contact_video_path}"
            )

        if not args.preflight_only:
            make_contact_sheet(
                contact_video_path,
                sheet_path,
            )

        jobs.append({
            "annotation_job_id":
                annotation_job_id,
            "video_key":
                video_key,
            "source_group":
                source,
            "dataset":
                source,
            "video_path":
                video_path,
            "contact_sheet_path":
                str(sheet_path.resolve()),
            "contact_sheet_video_path":
                str(contact_video_path.resolve()),
            "contact_sheet_video_fps":
                2.0,
            "track_nodes": [
                node_by_id[key]
                for key in sorted(node_by_id)
            ],
            "sample_ids":
                sorted(sample_ids),
            "grounding_task_id":
                next(iter(task_ids)),
            "benchmark_ground_truth_used":
                False,
            "benchmark_question_text_used":
                False,
            "benchmark_options_used":
                False,
            "benchmark_solution_used":
                False,
            "historical_prediction_used":
                False,
        })

    jobs.sort(
        key=lambda row: row[
            "annotation_job_id"
        ]
    )

    source_counts = Counter(
        row["source_group"]
        for row in jobs
    )

    node_counts = Counter(
        len(row["track_nodes"])
        for row in jobs
    )

    if not args.preflight_only:
        manifest = (
            args.output
            / "s04_nextqa_annotation_manifest.jsonl"
        )

        atomic_jsonl(
            manifest,
            jobs,
        )

        protocol = {
            "schema_version":
                "s04_nextqa_positive_annotation_packages_v1",
            "status":
                "PASS",
            "jobs":
                len(jobs),
            "eligible_questions":
                len(eligible_ids),
            "unique_videos":
                len(groups),
            "excluded_questions":
                len(test_rows) - len(eligible_ids),
            "source_counts":
                dict(source_counts),
            "candidate_node_count_distribution":
                {
                    str(key): value
                    for key, value
                    in sorted(node_counts.items())
                },
            "benchmark_ground_truth_used":
                False,
            "benchmark_question_text_used":
                False,
            "benchmark_options_used":
                False,
            "benchmark_solution_used":
                False,
            "historical_prediction_used":
                False,
            "s18_sha256":
                sha256(args.s18),
            "graph_file_count":
                len(graph_paths),
            "manifest":
                str(manifest),
            "manifest_sha256":
                sha256(manifest),
        }

        atomic_json(
            args.output
            / "s31p_protocol.json",
            protocol,
        )

    print("=" * 100)
    print(
        "S31P INTENTBENCH POSITIVE ANNOTATION PACKAGES"
    )
    print("=" * 100)
    print("Questions:", len(eligible_ids))
    print("Unique videos / jobs:", len(groups))
    print("Excluded questions:", len(test_rows) - len(eligible_ids))
    print("Source counts:", dict(source_counts))
    print(
        "Candidate node counts:",
        dict(sorted(node_counts.items())),
    )
    print(
        "Contact sheets generated:",
        "NO (preflight)"
        if args.preflight_only
        else "YES",
    )
    print("Benchmark GT used: NO")
    print("Benchmark questions used: NO")
    print("Benchmark options used: NO")
    print("Historical predictions used: NO")
    print(
        "FINAL_AUDIT:",
        "PASS",
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--s18",
        type=Path,
        default=S18,
    )
    parser.add_argument(
        "--graph_root",
        type=Path,
        default=S19_GRAPH_ROOT,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )
    parser.add_argument(
        "--preflight_only",
        action="store_true",
    )

    return parser.parse_args()


if __name__ == "__main__":
    prepare(parse_args())
