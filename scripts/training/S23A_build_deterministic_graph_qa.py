#!/usr/bin/env python3
"""Build leakage-safe deterministic graph-literacy QA for Graph-SFT.

No original question, answer, solution, clean_list, final_answer, or prediction
field is read. Labels are deterministically derived from frozen graph numbers.
Splitting is performed by source-video identity.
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
from collections import Counter, defaultdict
from pathlib import Path


ROOT = _thg.ROOT
SOCIAL = ROOT / "outputs/social_iq/s06_structured_evidence/social_iq_s06_structured_evidence.jsonl"
MER24 = ROOT / "outputs/mer24/s06_v2_emotion_aware_structured_evidence/mer24_s06_v2_emotion_aware_structured_evidence.jsonl"
SAMPLES = ROOT / "outputs/sample_lists/all_samples.json"
OUTPUT = ROOT / "outputs/training/s23a_deterministic_graph_qa_v1"

FORBIDDEN_KEYS = {
    "solution", "solutions", "clean_list",
    "final_answer", "prediction", "predictions", "correctness",
}

PROTOCOL = {
    "schema_version": "s23a.graph_qa.v1",
    "split_unit": "video",
    "split_rule": "sha256('S23A_V1|' + video_key), first 8 bytes modulo 10; 0=development",
    "development_fraction": 0.10,
    "thresholds": {
        "duration_short_max": 0.33,
        "duration_long_min": 0.67,
        "coverage_difference_min": 0.15,
        "start_frame_difference_min": 2,
        "dominant_direction_probability_min": 0.70,
        "direction_margin_min": 0.25,
        "distance_change_absolute_min": 0.08,
        "co_visibility_low_max": 0.30,
        "co_visibility_high_min": 0.70,
        "overlap_absent_max": 0.05,
        "overlap_present_min": 0.30,
    },
    "scientific_integrity": {
        "original_question_used": False,
        "original_answer_used": False,
        "solution_used": False,
        "prediction_used": False,
        "correctness_used": False,
        "labels_derived_only_from_frozen_graph_fields": True,
        "threshold_tuning_on_evaluation_labels": False,
    },
}


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def stable_id(*parts: object) -> str:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return "gqa_" + hashlib.sha256(payload).hexdigest()[:20]


def split_for_video(video_key: str) -> str:
    digest = hashlib.sha256(("S23A_V1|" + video_key).encode("utf-8")).digest()
    return "development" if int.from_bytes(digest[:8], "big") % 10 == 0 else "train"


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def fmt(value: float) -> str:
    return f"{float(value):.6f}"


def load_video_map(path: Path):
    # Intentionally access identity/path fields only.
    rows = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip()
        raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
        candidates = (
            row.get("video_path"), row.get("relative_video_path"),
            raw.get("video"), raw.get("path"),
        )
        video = next((str(v) for v in candidates if v), sample_id)
        result[sample_id] = Path(video).name or sample_id
    return result


def graph_context(facts):
    lines = ["Structured scene-graph facts:"]
    lines.extend(f"- {key}: {value}" for key, value in facts)
    return "\n".join(lines)


def append_example(output, *, dataset, sample_id, video_key, task, question,
                   choices, answer, evidence, facts):
    split = split_for_video(video_key)
    qa_id = stable_id(dataset, sample_id, task, question, answer)
    output.append({
        "qa_id": qa_id,
        "source_dataset": dataset,
        "source_sample_id": sample_id,
        "video_key": video_key,
        "split": split,
        "task_type": task,
        "graph_context": graph_context(facts),
        "question": question,
        "choices": choices,
        "target": {
            "answer": answer,
            "evidence": evidence,
        },
        "label_provenance": "deterministic_frozen_graph_rule",
    })


def add_node_tasks(output, dataset, sample_id, video_key, nodes):
    valid = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("visual_node_id", "")).strip()
        coverage = node.get("coverage_ratio")
        first = node.get("first_frame")
        last = node.get("last_frame")
        if node_id and finite_number(coverage) and finite_number(first) and finite_number(last):
            valid.append((node_id, float(coverage), int(first), int(last)))

    for node_id, coverage, first, last in valid:
        if coverage <= PROTOCOL["thresholds"]["duration_short_max"]:
            label = "short"
        elif coverage >= PROTOCOL["thresholds"]["duration_long_min"]:
            label = "long"
        else:
            label = "medium"
        append_example(
            output, dataset=dataset, sample_id=sample_id, video_key=video_key,
            task="temporal_duration_bin",
            question=f"For how much of the sampled video is {node_id} visible?",
            choices=["short", "medium", "long"], answer=label,
            evidence={"node": node_id, "coverage_ratio": round(coverage, 6)},
            facts=[(f"{node_id}.coverage_ratio", fmt(coverage))],
        )

    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            a, b = valid[i], valid[j]
            if abs(a[2] - b[2]) >= PROTOCOL["thresholds"]["start_frame_difference_min"]:
                answer = a[0] if a[2] < b[2] else b[0]
                append_example(
                    output, dataset=dataset, sample_id=sample_id, video_key=video_key,
                    task="temporal_first_appearance",
                    question=f"Which node appears earlier, {a[0]} or {b[0]}?",
                    choices=[a[0], b[0]], answer=answer,
                    evidence={
                        a[0]: {"first_frame": a[2]},
                        b[0]: {"first_frame": b[2]},
                    },
                    facts=[
                        (f"{a[0]}.first_frame", str(a[2])),
                        (f"{b[0]}.first_frame", str(b[2])),
                    ],
                )
            if abs(a[1] - b[1]) >= PROTOCOL["thresholds"]["coverage_difference_min"]:
                answer = a[0] if a[1] > b[1] else b[0]
                append_example(
                    output, dataset=dataset, sample_id=sample_id, video_key=video_key,
                    task="temporal_longer_presence",
                    question=f"Which node remains visible for a larger fraction of the video, {a[0]} or {b[0]}?",
                    choices=[a[0], b[0]], answer=answer,
                    evidence={
                        a[0]: {"coverage_ratio": round(a[1], 6)},
                        b[0]: {"coverage_ratio": round(b[1], 6)},
                    },
                    facts=[
                        (f"{a[0]}.coverage_ratio", fmt(a[1])),
                        (f"{b[0]}.coverage_ratio", fmt(b[1])),
                    ],
                )


def directional_label(first, second, first_name, second_name):
    if not finite_number(first) or not finite_number(second):
        return None
    first, second = float(first), float(second)
    t = PROTOCOL["thresholds"]
    if max(first, second) < t["dominant_direction_probability_min"]:
        return None
    if abs(first - second) < t["direction_margin_min"]:
        return None
    return first_name if first > second else second_name


def add_geometry_tasks(output, dataset, sample_id, video_key, *, a, b, geometry, prefix=""):
    if not isinstance(geometry, dict) or not a or not b:
        return
    mapping = {
        "left": geometry.get(prefix + "first_left_of_second", geometry.get("a_left_of_b_fraction")),
        "right": geometry.get(prefix + "first_right_of_second", geometry.get("a_right_of_b_fraction")),
        "above": geometry.get(prefix + "first_above_second", geometry.get("a_above_b_fraction")),
        "below": geometry.get(prefix + "first_below_second", geometry.get("a_below_b_fraction")),
    }
    horizontal = directional_label(mapping["left"], mapping["right"], "left_of", "right_of")
    if horizontal:
        append_example(
            output, dataset=dataset, sample_id=sample_id, video_key=video_key,
            task="spatial_horizontal_relation",
            question=f"What is the dominant horizontal position of {a} relative to {b}?",
            choices=["left_of", "right_of"], answer=horizontal,
            evidence={"subject": a, "object": b, "relation": horizontal},
            facts=[
                (f"P({a} left_of {b})", fmt(mapping["left"])),
                (f"P({a} right_of {b})", fmt(mapping["right"])),
            ],
        )
    vertical = directional_label(mapping["above"], mapping["below"], "above", "below")
    if vertical:
        append_example(
            output, dataset=dataset, sample_id=sample_id, video_key=video_key,
            task="spatial_vertical_relation",
            question=f"What is the dominant vertical position of {a} relative to {b}?",
            choices=["above", "below"], answer=vertical,
            evidence={"subject": a, "object": b, "relation": vertical},
            facts=[
                (f"P({a} above {b})", fmt(mapping["above"])),
                (f"P({a} below {b})", fmt(mapping["below"])),
            ],
        )

    delta = geometry.get("expected_late_minus_early_distance", geometry.get("late_minus_early_distance"))
    if finite_number(delta) and abs(float(delta)) >= PROTOCOL["thresholds"]["distance_change_absolute_min"]:
        label = "moving_apart" if float(delta) > 0 else "approaching"
        append_example(
            output, dataset=dataset, sample_id=sample_id, video_key=video_key,
            task="spatial_distance_change",
            question=f"Across the sampled video, are {a} and {b} approaching or moving apart?",
            choices=["approaching", "moving_apart"], answer=label,
            evidence={"subject": a, "object": b, "relation": label,
                      "late_minus_early_distance": round(float(delta), 6)},
            facts=[("late_minus_early_normalized_distance", fmt(delta))],
        )

    covis = geometry.get("expected_co_visible_ratio", geometry.get("co_visible_ratio"))
    if finite_number(covis):
        low = PROTOCOL["thresholds"]["co_visibility_low_max"]
        high = PROTOCOL["thresholds"]["co_visibility_high_min"]
        label = "high" if float(covis) >= high else "low" if float(covis) <= low else None
        if label:
            append_example(
                output, dataset=dataset, sample_id=sample_id, video_key=video_key,
                task="temporal_co_visibility",
                question=f"Is the co-visibility of {a} and {b} low or high?",
                choices=["low", "high"], answer=label,
                evidence={"subject": a, "object": b,
                          "co_visible_ratio": round(float(covis), 6)},
                facts=[("co_visible_ratio", fmt(covis))],
            )

    overlap = geometry.get("expected_positive_iou_frame_fraction", geometry.get("positive_iou_frame_fraction"))
    if finite_number(overlap):
        absent = PROTOCOL["thresholds"]["overlap_absent_max"]
        present = PROTOCOL["thresholds"]["overlap_present_min"]
        label = "present" if float(overlap) >= present else "absent" if float(overlap) <= absent else None
        if label:
            append_example(
                output, dataset=dataset, sample_id=sample_id, video_key=video_key,
                task="spatial_overlap_evidence",
                question=f"Do the tracked regions of {a} and {b} show persistent overlap?",
                choices=["absent", "present"], answer=label,
                evidence={"subject": a, "object": b,
                          "positive_iou_frame_fraction": round(float(overlap), 6)},
                facts=[("positive_iou_frame_fraction", fmt(overlap))],
            )


def social_examples(rows, video_map):
    output = []
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip()
        if not sample_id:
            continue
        video_key = video_map.get(sample_id, sample_id)
        add_node_tasks(output, "Socialiq", sample_id, video_key, row.get("visual_nodes", []))
        for pair in row.get("referent_pair_geometry", []):
            if not isinstance(pair, dict):
                continue
            geometry = pair.get("aggregated_geometry")
            add_geometry_tasks(
                output, "Socialiq", sample_id, video_key,
                a=str(pair.get("referent_a", "")).strip(),
                b=str(pair.get("referent_b", "")).strip(),
                geometry=geometry, prefix="probability_",
            )
    return output


def mer_examples(rows, video_map):
    output = []
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip()
        if not sample_id:
            continue
        video_key = video_map.get(sample_id, sample_id)
        add_node_tasks(output, "MER24", sample_id, video_key, row.get("visual_nodes", []))
        for pair in row.get("person_pair_geometry", []):
            if not isinstance(pair, dict):
                continue
            add_geometry_tasks(
                output, "MER24", sample_id, video_key,
                a=str(pair.get("visual_node_a", "")).strip(),
                b=str(pair.get("visual_node_b", "")).strip(),
                geometry=pair,
            )
    return output


def recursively_find_forbidden(value, location="$", found=None):
    found = [] if found is None else found
    if isinstance(value, dict):
        for key, child in value.items():
            child_location = f"{location}.{key}"
            if str(key).lower() in FORBIDDEN_KEYS:
                found.append(child_location)
            recursively_find_forbidden(child, child_location, found)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            recursively_find_forbidden(child, f"{location}[{index}]", found)
    return found


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main(args):
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    video_map = load_video_map(args.samples)
    social_rows = list(read_jsonl(args.social))
    mer_rows = list(read_jsonl(args.mer24))
    examples = social_examples(social_rows, video_map) + mer_examples(mer_rows, video_map)

    deduplicated = {}
    for example in examples:
        deduplicated[example["qa_id"]] = example
    examples = sorted(deduplicated.values(), key=lambda x: (x["split"], x["video_key"], x["qa_id"]))
    train = [x for x in examples if x["split"] == "train"]
    development = [x for x in examples if x["split"] == "development"]

    train_videos = {x["video_key"] for x in train}
    dev_videos = {x["video_key"] for x in development}
    forbidden = recursively_find_forbidden(examples)
    ids = [x["qa_id"] for x in examples]
    task_counts = Counter(x["task_type"] for x in examples)
    dataset_counts = Counter(x["source_dataset"] for x in examples)
    split_counts = Counter(x["split"] for x in examples)
    split_dataset_counts = {
        split: dict(Counter(x["source_dataset"] for x in examples if x["split"] == split))
        for split in ("train", "development")
    }

    checks = {
        "examples_nonempty": bool(examples),
        "qa_ids_unique": len(ids) == len(set(ids)),
        "train_nonempty": bool(train),
        "development_nonempty": bool(development),
        "video_disjoint": not (train_videos & dev_videos),
        "no_forbidden_fields": not forbidden,
        "all_targets_structured": all(
            isinstance(x.get("target"), dict)
            and isinstance(x["target"].get("answer"), str)
            and isinstance(x["target"].get("evidence"), dict)
            for x in examples
        ),
    }

    summary = {
        "schema_version": PROTOCOL["schema_version"],
        "checks": checks,
        "counts": {
            "examples": len(examples),
            "videos": len(train_videos | dev_videos),
            "split_examples": dict(split_counts),
            "split_videos": {"train": len(train_videos), "development": len(dev_videos)},
            "datasets": dict(dataset_counts),
            "split_datasets": split_dataset_counts,
            "tasks": dict(task_counts),
        },
        "forbidden_field_locations": forbidden[:20],
        "protocol": PROTOCOL,
    }

    write_jsonl(output_dir / "s23a_train.jsonl", train)
    write_jsonl(output_dir / "s23a_development.jsonl", development)
    (output_dir / "s23a_protocol.json").write_text(
        json.dumps(PROTOCOL, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "s23a_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("=" * 108)
    print("S23A — DETERMINISTIC GRAPH QA")
    print("=" * 108)
    print("Examples:", len(examples))
    print("Videos:", len(train_videos | dev_videos))
    print("Split examples:", dict(split_counts))
    print("Split videos:", {"train": len(train_videos), "development": len(dev_videos)})
    print("Dataset counts:", dict(dataset_counts))
    print("Task counts:", dict(task_counts))
    print("Video overlap:", len(train_videos & dev_videos))
    print("Original question used: NO")
    print("Original answer used: NO")
    print("Solution used: NO")
    print("Prediction used: NO")
    print("Output:", output_dir)
    final = all(checks.values())
    print("FINAL_AUDIT:", "PASS" if final else "FAIL")
    if not final:
        print("Failed checks:", [key for key, passed in checks.items() if not passed])
        raise SystemExit(1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--social", type=Path, default=SOCIAL)
    parser.add_argument("--mer24", type=Path, default=MER24)
    parser.add_argument("--samples", type=Path, default=SAMPLES)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
