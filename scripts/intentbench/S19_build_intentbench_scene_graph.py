#!/usr/bin/env python3
"""Build frozen IntentBench SAM3 person-centric scene graphs.

Stages:
  prepare  Build deduplicated (video, prompt-set) grounding tasks.
  ground   Run SAM3 with the frozen tracking/filtering protocol from script 26.
  graph    Convert tracks to per-question nodes, spatial relations and text.
  audit    Verify coverage and absence of forbidden GT/result fields.

The script intentionally never reads answer, solution, prediction or correctness.
All outputs are isolated below outputs/intentbench/s19_scene_graph_v1.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = _thg.ROOT
DEFAULT_MANIFEST = (
    PROJECT_ROOT / "outputs/intentbench/s18_frozen_manifest/"
    "intentbench_s18_inference_safe_2689.json"
)
DEFAULT_LEGACY = (
    PROJECT_ROOT / "scripts/26_batch_sam3_full_person_grounding_v2.py"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/intentbench/s19_scene_graph_v1"
DEFAULT_CHECKPOINT = _thg.SAM

FORBIDDEN_FIELDS = {"answer", "solution", "prediction", "correctness", "final_answer"}
NEAR_THRESHOLD = 0.35
FAR_THRESHOLD = 0.65
MIN_COMMON_FRAMES = 3


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def extract_rows(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("samples", "rows", "items", "manifest", "inference_samples"):
            if isinstance(data.get(key), list):
                return data[key]
    raise RuntimeError("Cannot find a row list in the S18 manifest.")


def assert_no_forbidden_fields(value, location="root"):
    if isinstance(value, dict):
        bad = sorted(set(value) & FORBIDDEN_FIELDS)
        if bad:
            raise RuntimeError(f"Forbidden fields at {location}: {bad}")
        for key, child in value.items():
            assert_no_forbidden_fields(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_no_forbidden_fields(child, f"{location}[{index}]")


def first_present(row, names, required=True):
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return value
    if required:
        raise RuntimeError(f"Missing required field; tried {names}")
    return ""


def question_of(row):
    return str(first_present(row, ("question", "problem", "query")))


def sample_id_of(row):
    return str(first_present(row, ("sample_id", "qid", "id")))


def dataset_of(row):
    return str(first_present(row, ("dataset", "source", "subset"), required=False) or "IntentBench")


def video_path_of(row):
    value = first_present(
        row,
        ("video_path", "video_abs_path", "resolved_video_path", "local_video_path", "video"),
    )
    path = Path(str(value))
    if not path.is_absolute():
        candidates = [
            PROJECT_ROOT / path,
            _thg.INTENT / path,
            _thg.INTENT / 'videos' / path,
        ]
        existing = [p for p in candidates if p.exists()]
        if len(existing) != 1:
            raise RuntimeError(f"Cannot uniquely resolve video path: {value}")
        path = existing[0]
    return str(path.resolve())


def infer_prompts(question):
    q = question.lower()
    rules = [
        ("woman", ("woman", "women", "female", "lady", "mother", "wife")),
        ("man", ("man", "men", "male", "guy", "father", "husband")),
        ("boy", ("boy", "son")),
        ("girl", ("girl", "daughter")),
    ]
    prompts = []
    for prompt, words in rules:
        if any(re.search(rf"\b{re.escape(word)}\b", q) for word in words):
            prompts.append(prompt)
    if not prompts:
        prompts = ["person"]
    return prompts[:2]


def task_id(video_path, prompts):
    payload = json.dumps(
        {"video_path": video_path, "prompts": sorted(prompts)},
        ensure_ascii=False,
        sort_keys=True,
    )
    return "ibg_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


EXCLUDED_ID = "IntentBench_002675"


def aligned_rows(rows):
    ids = {sample_id_of(row) for row in rows}
    if len(rows) != 2689 or len(ids) != 2689 or EXCLUDED_ID not in ids:
        raise ValueError("Aligned mode requires the complete 2689-row S18 manifest")
    return [row for row in rows if sample_id_of(row) != EXCLUDED_ID]


def prepare(args):
    data = read_json(args.manifest)
    assert_no_forbidden_fields(data)
    rows = extract_rows(data)
    if len(rows) != 2689:
        raise RuntimeError(f"Expected 2689 S18 rows, got {len(rows)}")

    if args.aligned:
        rows = aligned_rows(rows)
        if (Path(args.output) / "graphs" / (EXCLUDED_ID + ".json")).exists():
            raise FileExistsError("Use a fresh output directory for aligned S19")
    row_records = []
    video_prompts = defaultdict(set)
    seen_ids = set()
    for row in rows:
        sid = sample_id_of(row)
        if sid in seen_ids:
            raise RuntimeError(f"Duplicate sample ID: {sid}")
        seen_ids.add(sid)
        question = question_of(row)
        video_path = video_path_of(row)
        if not Path(video_path).is_file():
            raise RuntimeError(f"Missing video for {sid}: {video_path}")
        prompts = infer_prompts(question)
        video_prompts[video_path].update(prompts)
        row_records.append({
            "sample_id": sid,
            "dataset": dataset_of(row),
            "question": question,
            "video_path": video_path,
            "sam3_prompts": prompts,
        })

    output = Path(args.output)
    prompt_order = {"woman": 0, "man": 1, "boy": 2, "girl": 3, "person": 4}
    video_to_task = {}
    tasks_list = []
    for video_path, prompt_set in video_prompts.items():
        prompts = sorted(prompt_set, key=lambda x: (prompt_order.get(x, 99), x))
        tid = task_id(video_path, prompts)
        video_to_task[video_path] = tid
        tasks_list.append({
            "task_id": tid,
            "video_path": video_path,
            "sam3_prompts": prompts,
        })
    tasks_list.sort(key=lambda x: x["task_id"])
    mappings = [{
        "sample_id": x["sample_id"],
        "dataset": x["dataset"],
        "question": x["question"],
        "task_id": video_to_task[x["video_path"]],
        "sam3_prompts": x["sam3_prompts"],
    } for x in row_records]
    write_json(output / "grounding_tasks.json", tasks_list)
    write_json(output / "sample_task_map.json", mappings)
    write_json(output / "prepare_summary.json", {
        "protocol": "intentbench_s19_frozen_v1",
        "manifest": str(Path(args.manifest).resolve()),
        "question_rows": len(mappings),
        "unique_videos": len({x["video_path"] for x in tasks_list}),
        "grounding_tasks": len(tasks_list),
        "prompt_set_counts": dict(Counter(",".join(x["sam3_prompts"]) for x in tasks_list)),
        "ground_truth_used": False,
    })
    print("=" * 100)
    print("S19 PREPARE FINISHED")
    print("Question rows:", len(mappings))
    print("Unique videos:", len({x["video_path"] for x in tasks_list}))
    print("Grounding tasks:", len(tasks_list))
    print("GT used: NO")
    print("Output:", output)


def load_legacy(path, checkpoint):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"Legacy grounding source not found: {path}")
    if not Path(checkpoint).is_file():
        raise RuntimeError(f"SAM3 checkpoint not found: {checkpoint}")
    spec = importlib.util.spec_from_file_location("frozen_sam3_grounding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CHECKPOINT_PATH = str(checkpoint)
    return module


def safe_ground_one(module, predictor, task):
    video_path = Path(task["video_path"])
    prompts = list(task["sam3_prompts"])
    info = module.sample_frame_indices(video_path)
    frames = info["frame_indices"]
    if not frames:
        raise RuntimeError("No sampled frames")
    width, height = info["width"], info["height"]
    response = predictor.handle_request({"type": "start_session", "resource_path": str(video_path)})
    session_id = response["session_id"]
    raw = defaultdict(list)
    warnings = []
    try:
        for frame in frames:
            for prompt in prompts:
                try:
                    response = predictor.handle_request({
                        "type": "add_prompt", "session_id": session_id,
                        "frame_index": int(frame), "text": prompt,
                    })
                    raw[frame].extend(module.extract_objects_from_outputs(
                        response["outputs"], frame, prompt, width, height
                    ))
                except Exception as exc:
                    warnings.append({"frame": int(frame), "prompt": prompt, "error": str(exc)})
    finally:
        try:
            predictor.handle_request({"type": "close_session", "session_id": session_id})
        except Exception:
            pass

    deduped = {}
    for frame in frames:
        groups = defaultdict(list)
        for obj in raw.get(frame, []):
            groups[obj["prompt"]].append(obj)
        deduped[frame] = []
        for objects in groups.values():
            deduped[frame].extend(module.dedup_same_frame_objects(objects))
    all_tracks = module.build_tracks(deduped, frames, width, height)
    tracks = module.summarize_and_filter_tracks(all_tracks, len(frames))
    return {
        "task_id": task["task_id"],
        "video_path": str(video_path),
        "sam3_prompts": prompts,
        "video_meta": {
            "total_frames": info["total_frames"], "fps": info["fps"],
            "width": width, "height": height,
        },
        "sampled_frame_indices": frames,
        "stats": {
            "num_prompts": len(prompts), "num_sampled_frames": len(frames),
            "raw_detection_count": sum(len(x) for x in raw.values()),
            "dedup_detection_count": sum(len(x) for x in deduped.values()),
            "num_tracks_before_filter": len(all_tracks),
            "num_tracks_after_filter": len(tracks),
        },
        "tracks": tracks,
        "warnings": warnings,
        "status": "ok",
        "ground_truth_used": False,
    }


def ground(args):
    output = Path(args.output)
    task_path = output / "grounding_tasks.json"
    if not task_path.exists():
        raise RuntimeError("Run --stage prepare first.")
    tasks = read_json(task_path)
    module = load_legacy(args.legacy_grounding_script, args.checkpoint)
    print("Building SAM3 predictor from", args.checkpoint)
    predictor = module.build_sam3_video_predictor(checkpoint_path=str(args.checkpoint))
    result_dir = output / "grounding"
    result_dir.mkdir(parents=True, exist_ok=True)
    completed = errors = skipped = 0
    for index, task in enumerate(tasks, 1):
        destination = result_dir / f"{task['task_id']}.json"
        if destination.exists() and not args.overwrite:
            skipped += 1
            print(f"[{index:04d}/{len(tasks):04d}] SKIP {task['task_id']}")
            continue
        try:
            result = safe_ground_one(module, predictor, task)
            write_json(destination, result)
            completed += 1
            print(
                f"[{index:04d}/{len(tasks):04d}] OK {task['task_id']} "
                f"tracks={result['stats']['num_tracks_after_filter']}"
            )
        except Exception as exc:
            errors += 1
            print(f"[{index:04d}/{len(tasks):04d}] ERROR {task['task_id']}: {exc}")
        gc.collect()
        try:
            module.cleanup_cuda()
        except Exception:
            pass
    available = sum((result_dir / f"{x['task_id']}.json").exists() for x in tasks)
    write_json(output / "grounding_summary.json", {
        "requested_tasks": len(tasks), "available_results": available,
        "completed_this_run": completed, "skipped_this_run": skipped,
        "errors_this_run": errors, "checkpoint": str(args.checkpoint),
        "ground_truth_used": False,
    })
    print("=" * 100)
    print("S19 GROUND FINISHED")
    print("Available:", available, "/", len(tasks))
    print("Errors this run:", errors)
    print("GT used: NO")


def person_node(track):
    trajectory = [{
        "frame": x["frame"], "bbox": x["bbox"], "center": x["center"],
        "mask_area_ratio": x.get("mask_area_ratio", 0),
        "bbox_area_ratio": x.get("bbox_area_ratio", 0),
    } for x in track.get("objects", [])]
    return {
        "node_id": track["track_name"], "node_type": "person",
        "category": track.get("prompt", "person"), "semantic_category": "person",
        "trajectory": trajectory,
        "temporal_info": {
            "first_frame": track.get("first_frame", -1),
            "last_frame": track.get("last_frame", -1),
            "num_frames": track.get("num_frames", 0),
            "coverage_ratio": track.get("coverage_ratio", 0),
        },
        "visual_quality": {
            "mean_mask_area_ratio": track.get("mean_mask_area_ratio", 0),
            "mean_bbox_area_ratio": track.get("mean_bbox_area_ratio", 0),
            "quality_score": track.get("quality_score", 0),
        },
    }


def scene_category(question):
    q = question.lower()
    rules = {
        "office": ("office", "desk", "workplace"),
        "kitchen": ("kitchen", "cook"),
        "living_room": ("living room", "sofa", "couch"),
        "outdoor": ("outside", "outdoor", "street", "park"),
        "room": ("room", "indoor"),
    }
    for category, words in rules.items():
        if any(re.search(rf"\b{re.escape(word)}\b", q) for word in words):
            return category
    return "unknown_scene"


def normalized_distance(a, b, width, height):
    diagonal = math.hypot(width, height)
    return math.hypot(a[0] - b[0], a[1] - b[1]) / max(diagonal, 1e-9)


def pair_relations(a, b, width, height):
    ta = {x["frame"]: x for x in a["trajectory"]}
    tb = {x["frame"]: x for x in b["trajectory"]}
    common = sorted(set(ta) & set(tb))
    if len(common) < MIN_COMMON_FRAMES:
        return []
    counts = Counter()
    distances = []
    for frame in common:
        ca, cb = ta[frame]["center"], tb[frame]["center"]
        distance = normalized_distance(ca, cb, width, height)
        distances.append(distance)
        counts["near"] += distance < NEAR_THRESHOLD
        counts["far"] += distance > FAR_THRESHOLD
        counts["left_of"] += ca[0] < cb[0]
        counts["right_of"] += ca[0] >= cb[0]
        counts["above"] += ca[1] < cb[1]
        counts["below"] += ca[1] >= cb[1]
    n = len(common)
    names = []
    if counts["near"] / n > .5:
        names.append("near")
    elif counts["far"] / n > .5:
        names.append("far")
    if counts["left_of"] / n > .6:
        names.append("left_of")
    elif counts["right_of"] / n > .6:
        names.append("right_of")
    if counts["above"] / n > .6:
        names.append("above")
    elif counts["below"] / n > .6:
        names.append("below")
    names.append("co_present")
    return [{
        "relation": name, "num_common_frames": n,
        "support_fraction": 1.0 if name == "co_present" else round(counts[name] / n, 4),
        "mean_normalized_center_distance": round(sum(distances) / n, 6),
    } for name in names]


def graph(args):
    output = Path(args.output)
    mappings = read_json(output / "sample_task_map.json")
    grounding_dir = output / "grounding"
    graph_dir = output / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    errors = 0
    for index, item in enumerate(mappings, 1):
        tid = item["task_id"]
        if tid not in cache:
            path = grounding_dir / f"{tid}.json"
            if not path.exists():
                errors += 1
                print("MISSING grounding:", tid)
                continue
            cache[tid] = read_json(path)
        grounding = cache[tid]
        # A video is grounded once with the union of prompts requested by all
        # of its questions. Restore the question-specific view here so extra
        # prompts cannot add irrelevant person nodes to an individual sample.
        selected_prompts = set(item["sam3_prompts"])
        nodes = [
            person_node(x) for x in grounding.get("tracks", [])
            if x.get("prompt", "person") in selected_prompts
        ]
        scene = {"node_id": "scene_1", "node_type": "scene", "category": scene_category(item["question"])}
        nodes.append(scene)
        persons = [x for x in nodes if x["node_type"] == "person"]
        meta = grounding["video_meta"]
        relations = []
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                for relation in pair_relations(persons[i], persons[j], meta["width"], meta["height"]):
                    relations.append({
                        "subject": persons[i]["node_id"], "relation": relation["relation"],
                        "object": persons[j]["node_id"], "evidence": relation,
                    })
        for person in persons:
            relations.append({
                "subject": person["node_id"], "relation": "located_in",
                "object": "scene_1", "evidence": {"source": "video_presence"},
            })
        lines = ["Verified person-centric video scene graph:"]
        for node in persons:
            temporal = node["temporal_info"]
            lines.append(
                f"- {node['node_id']} ({node['category']}): observed in "
                f"{temporal['num_frames']} sampled frames; coverage={temporal['coverage_ratio']}."
            )
        for rel in relations:
            lines.append(f"- ({rel['subject']}, {rel['relation']}, {rel['object']})")
        result = {
            "sample_id": item["sample_id"], "dataset": item["dataset"],
            "grounding_task_id": tid, "schema_version": "intentbench_s19_graph_v1",
            "scene_graph": {"nodes": nodes, "relations": relations},
            "structured_evidence_text": "\n".join(lines),
            "scientific_integrity": {
                "ground_truth_used": False, "question_used_for_prompt_selection": True,
                "question_used_for_scene_keyword": True, "threshold_tuning": False,
            },
        }
        write_json(graph_dir / f"{item['sample_id']}.json", result)
        if index % 200 == 0 or index == len(mappings):
            print(f"[{index}/{len(mappings)}] graphs built")
    write_json(output / "graph_summary.json", {
        "requested_samples": len(mappings),
        "graph_files": len(list(graph_dir.glob("*.json"))),
        "missing_grounding": errors, "ground_truth_used": False,
    })
    print("=" * 100)
    print("S19 GRAPH FINISHED")
    print("Graphs:", len(list(graph_dir.glob("*.json"))), "/", len(mappings))
    print("GT used: NO")


def audit(args):
    output = Path(args.output)
    tasks = read_json(output / "grounding_tasks.json")
    mappings = read_json(output / "sample_task_map.json")
    grounding_files = list((output / "grounding").glob("*.json"))
    graph_files = list((output / "graphs").glob("*.json"))
    for path in grounding_files + graph_files:
        assert_no_forbidden_fields(read_json(path), str(path))
    nq, nv = (2688, 632) if args.aligned else (2689, 633)
    checks = {
        f"question_rows_{nq}": len(mappings) == nq,
        f"unique_sample_ids_{nq}": len({x["sample_id"] for x in mappings}) == nq,
        f"unique_videos_{nv}": len({x["video_path"] for x in tasks}) == nv,
        "all_grounding_tasks_present": len(grounding_files) == len(tasks),
        "all_graphs_present": len(graph_files) == len(mappings),
        "forbidden_fields_absent": True,
    }
    if args.aligned:
        expected = {sample_id_of(row) for row in aligned_rows(extract_rows(read_json(args.manifest)))}
        checks["aligned_map"] = {row["sample_id"] for row in mappings} == expected
        checks["aligned_graphs"] = {p.stem for p in graph_files} == expected and all(
            read_json(p)["sample_id"] == p.stem for p in graph_files
        )
        checks["grounding_ids"] = {p.stem for p in grounding_files} == {row["task_id"] for row in tasks}
    write_json(output / "audit_summary.json", checks)
    print("=" * 100)
    print("S19 FINAL AUDIT")
    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    if not all(checks.values()):
        raise SystemExit(1)
    if args.aligned:
        write_json(output / "s19_exclusion_aware_audit.json", {
            "schema_version": "release_s19_alignment_v1", "checks": checks,
            "excluded_sample_ids": [EXCLUDED_ID], "question_graphs": len(graph_files),
        })


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("prepare", "ground", "graph", "audit", "all"))
    parser.add_argument("--aligned", action="store_true", help="Apply the fixed 2688-question evaluation split")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--legacy-grounding-script", type=Path, default=DEFAULT_LEGACY)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.stage in ("prepare", "all"):
        prepare(args)
    if args.stage in ("ground", "all"):
        ground(args)
    if args.stage in ("graph", "all"):
        graph(args)
    if args.stage in ("audit", "all"):
        audit(args)


if __name__ == "__main__":
    main()
