import thg_paths as _thg

import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/intentbench"

QUEUE = (
    BASE / "s31as_identity_link_audit_v1"
    / "manual_review_queue.jsonl"
)
GRAPH_ROOT = BASE / "s31r_predicted_graph_v1/graphs"
MANIFEST = (
    BASE / "s18_frozen_manifest"
    / "intentbench_s18_inference_safe_2689.json"
)
VIDEO_ROOT = _thg.INTENT / 'videos'
OUT = BASE / "s31at_identity_manual_review_v1"
IMAGES = OUT / "images"

IMAGES.mkdir(parents=True, exist_ok=True)

data = json.loads(MANIFEST.read_text(encoding="utf-8"))
if isinstance(data, dict):
    data = next(
        data[k] for k in (
            "samples", "rows", "items",
            "manifest", "inference_samples"
        )
        if isinstance(data.get(k), list)
    )

manifest = {str(r["sample_id"]): r for r in data}

cases = [
    json.loads(line)
    for line in QUEUE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

review_rows = []
image_count = 0
missing_videos = []

for case in cases:
    sid = case["sample_id"]

    graph = json.loads(
        (GRAPH_ROOT / f"{sid}.json").read_text(
            encoding="utf-8"
        )
    )

    row = manifest[sid]
    raw = next(
        row[k] for k in (
            "video_path", "video_abs_path",
            "resolved_video_path", "local_video_path",
            "video"
        )
        if row.get(k)
    )

    video = VIDEO_ROOT / Path(str(raw)).name

    if not video.is_file():
        missing_videos.append(sid)
        continue

    people = [
        n for n in graph["scene_graph"]["nodes"]
        if n.get("node_type") == "person"
    ]

    cap = cv2.VideoCapture(str(video))
    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    # Select frames directly from the saved SAM3 trajectories.
    selected = set()

    for person in people:
        trajectory = person.get("trajectory", [])
        if not trajectory:
            continue

        indices = sorted(
            int(t["frame"]) for t in trajectory
        )
        selected.update([
            indices[0],
            indices[len(indices) // 2],
            indices[-1]
        ])

    if not selected:
        selected = {
            0,
            total_frames // 2,
            max(0, total_frames - 1)
        }

    indices = sorted(
        i for i in selected
        if 0 <= i < total_frames
    )

    # Limit each contact sheet to six frames.
    if len(indices) > 6:
        positions = np.linspace(
            0, len(indices) - 1, 6
        ).round().astype(int)
        indices = [indices[i] for i in positions]

    tiles = []

    for frame_id in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, frame = cap.read()

        if not ok:
            continue

        height, width = frame.shape[:2]

        for person in people:
            for t in person.get("trajectory", []):
                if int(t["frame"]) != frame_id:
                    continue

                x1, y1, x2, y2 = map(int, t["bbox"])

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2),
                    (0, 220, 0), 2
                )
                cv2.putText(
                    frame,
                    str(person["node_id"]),
                    (max(0, x1), max(18, y1)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 220, 0), 2
                )

        scale = min(480 / width, 270 / height)
        new_size = (
            max(1, int(width * scale)),
            max(1, int(height * scale))
        )
        resized = cv2.resize(frame, new_size)

        tile = np.zeros((300, 480, 3), dtype=np.uint8)
        tile[:resized.shape[0], :resized.shape[1]] = resized

        cv2.putText(
            tile,
            f"Frame {frame_id}",
            (10, 292),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 1
        )
        tiles.append(tile)

    cap.release()

    image_path = IMAGES / f"{sid}.jpg"

    if tiles:
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))

        rows = [
            np.hstack(tiles[i:i + 3])
            for i in range(0, len(tiles), 3)
        ]

        cv2.imwrite(str(image_path), np.vstack(rows))
        image_count += 1

    geometry_ids = [
        p["node_id"] for p in people
    ]

    for ref in case["semantic_references"]:
        description = " | ".join(
            str(x.get("description", ""))
            for x in ref["descriptions"]
        )

        review_rows.append({
            "sample_id": sid,
            "dataset": case["dataset"],
            "category": case["category"],
            "semantic_id": ref["node_id"],
            "geometry_ids": "|".join(geometry_ids),
            "semantic_description": description,
            "video_path": str(video),
            "contact_sheet": str(image_path),
            "human_decision": "",
            "mapped_geometry_id": "",
            "notes": ""
        })

output_csv = OUT / "identity_manual_review.csv"

with output_csv.open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(review_rows[0])
    )
    writer.writeheader()
    writer.writerows(review_rows)

print("Review cases:", len(cases))
print("Contact sheets:", image_count)
print("Review rows:", len(review_rows))
print("Missing videos:", missing_videos)
print("Output:", OUT)
