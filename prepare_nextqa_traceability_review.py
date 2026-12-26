#!/usr/bin/env python3
"""Prepare answer-blind random graph review and separate illustrative QA cases; CPU only."""
import argparse
import csv
import hashlib
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261120
REVIEW_FIELDS = ["unit_id", "sample_id", "video_id", "claim_type", "description", "reference_ids",
                 "video_path", "identity_correct", "semantic_support", "time_reviewable",
                 "gt_start_ratio", "gt_end_ratio", "reviewer_id", "notes"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rows(path):
    value = read(path)
    if isinstance(value, list):
        return value
    for key in ("samples", "rows", "items", "answers"):
        if isinstance(value.get(key), list):
            return value[key]
    raise ValueError(f"Cannot locate rows: {path}")


def sample_id(row):
    return str(row.get("sample_id", row.get("id", row.get("qid", ""))))


def index(path):
    values = rows(path)
    result = {sample_id(row): row for row in values}
    if not all(result) or len(result) != len(values):
        raise ValueError(f"Missing/duplicate IDs: {path}")
    return result


def claims_in_input(graph):
    """Only claims actually retained in the input, not omitted S05 annotations."""
    result = []
    for line in str(graph["structured_evidence_text"]).splitlines():
        if line.strip().startswith("{"):
            claim = json.loads(line)
            if not isinstance(claim, dict) or "claim_type" not in claim:
                raise ValueError("Unexpected serialized claim schema")
            result.append(claim)
    return result


def references(claim):
    evidence = claim.get("temporal_evidence", {})
    result = []
    for key in ("node_id", "subject_node_id", "object_node_id"):
        value = evidence.get(key)
        for item in value if isinstance(value, list) else [value]:
            if item is not None and str(item).strip():
                result.append(str(item).strip())
    return list(dict.fromkeys(result))


def interval(evidence):
    try:
        a, b = float(evidence["start_ratio"]), float(evidence["end_ratio"])
        if math.isfinite(a) and math.isfinite(b) and 0 <= a < b <= 1:
            return [a, b]
    except (KeyError, TypeError, ValueError):
        pass
    return None


def copy_context(root, target, sample, graph):
    """Controlled projection contains no QA text, options, answers or predictions."""
    sid = sample["sample_id"]
    retained = {key: graph[key] for key in (
        "sample_id", "schema_version", "grounding_task_id", "scene_graph",
        "structured_evidence_text", "scientific_integrity", "semantic_claim_source",
    ) if key in graph}
    write(target / "graphs" / f"{sid}.json", retained)
    task = str(graph.get("grounding_task_id", ""))
    grounding = root / "outputs/nextqa/s03_scene_graph_test_8564/grounding" / f"{task}.json"
    if task and grounding.is_file():
        record = read(grounding)
        write(target / "geometry_metadata" / f"{sid}.json", {
            key: record[key] for key in ("video_meta", "sampled_frame_indices", "stats", "warnings") if key in record
        })


def zip_folder(folder, destination):
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, str(path.relative_to(folder)))


def prepare(args):
    root = args.project_root.resolve()
    base = root / "outputs/nextqa"
    manifest_path = base / "s00_frozen_manifest/nextqa_test_8564.json"
    manifest = index(manifest_path)
    by_video = defaultdict(list)
    for sid, row in manifest.items():
        row = dict(row, sample_id=sid)
        by_video[str(row["video_id"])].append(row)
    if not 1 <= args.videos <= len(by_video) or args.claims_per_video < 1:
        raise ValueError("Invalid video/claim sample size")
    out = args.output_root or base / "s17_traceability_review_v1"
    if out.exists():
        raise SystemExit(f"Output already exists; preserve any manual reviews. Use a new --output-root: {out}")
    out.mkdir(parents=True)
    graph_root = base / "s06_predicted_graph_test_8564/graphs"
    rng = random.Random(args.seed)
    videos = rng.sample(sorted(by_video), args.videos)
    audit = out / "audit"
    records, review, selection = [], [], []
    for video in videos:
        # A random question view per random video, independent of QA correctness.
        sample = rng.choice(sorted(by_video[video], key=lambda row: row["sample_id"]))
        sid = sample["sample_id"]
        graph = read(graph_root / f"{sid}.json")
        if str(graph.get("sample_id")) != sid:
            raise ValueError(f"Graph ID mismatch: {sid}")
        claims = claims_in_input(graph)
        chosen = sorted(rng.sample(range(len(claims)), min(args.claims_per_video, len(claims))))
        known = {str(node["node_id"]) for node in graph.get("scene_graph", {}).get("nodes", [])
                 if node.get("node_type") == "person"}
        selection.append(dict(sample_id=sid, video_id=video, video_path=sample["video_path"],
                              retained_claims=len(claims), selected_claims=len(chosen)))
        copy_context(root, audit, sample, graph)
        for number in chosen:
            claim = claims[number]
            evidence = claim.get("temporal_evidence", {})
            refs = references(claim)
            unit = f"{sid}_claim_{number:03d}"
            records.append(dict(unit_id=unit, sample_id=sid, video_id=video, retained_claim_index=number,
                                claim=claim, reference_ids=refs, references_with_track_nodes=[ref for ref in refs if ref in known],
                                references_without_track_nodes=[ref for ref in refs if ref not in known],
                                predicted_interval=interval(evidence)))
            review.append(dict(unit_id=unit, sample_id=sid, video_id=video,
                               claim_type=claim["claim_type"], description=evidence.get("free_description") or evidence.get("core_label") or "",
                               reference_ids=";".join(refs), video_path=sample["video_path"]))
    with (audit / "claim_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(review)
    write(audit / "predicted_claims.json", records)
    write(audit / "sample_design.json", dict(seed=args.seed, sampled_videos=args.videos,
        population_videos=len(by_video), population_questions=len(manifest),
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        claims_per_video_cap=args.claims_per_video, sampled_claims=len(records),
        selected_claim_type_counts=dict(Counter(record["claim"]["claim_type"] for record in records)),
        no_claim_videos=sum(row["retained_claims"] == 0 for row in selection),
        sampling_unit="Uniform video -> uniform question graph view -> uniform retained claims, capped per video. Empty views are retained, not replaced.",
        qa_answers_or_predictions_used_for_selection=False,
        scope="Conditional claim quality on sampled graph views; not claim recall or an unweighted census of all test questions/claims.",
        videos=selection))
    guide = """# 图证据核验说明

随机核验包与 QA 对错无关：均匀抽视频，再随机抽该视频一道问题的图，最多随机抽三条实际输入过的语义声明；没有声明的视频保留在抽样记录中。

打开视频和 graphs 中的人物轨迹，填写 claim_review.csv：
- identity_correct: correct / incorrect / uncertain / na。所有声明引用都指向正确人物才填 correct；没有人物引用填 na，无法辨认填 uncertain。人物 ID 存在于图节点中只是结构覆盖，不是身份正确。
- semantic_support: supported / unsupported / uncertain / na。核验声明是否有视频证据支持；情绪与意图假设应单独报告“证据支持度”，不能当成真实内在状态的真值。na 只用于确实不适用，不能代替难判断。
- time_reviewable: yes / no / uncertain / na。先依据原视频填写该次事件的支持区间 gt_start_ratio / gt_end_ratio（0..1，须 start < end）；不要照抄模型区间。no 表示找不到对应支持事件；uncertain 表示无法可靠判断；na 表示非区间声明。
- reviewer_id、notes: 记录核验人和理由；不能把自动模型判断写成人工核验。

predicted_claims.json 保存待比较的预测区间。审核表刻意不显示预测区间和置信度。多个分散发生区间的声明请在 notes 标出，并暂填 uncertain，后续单独处理，不能填一个跨越无关事件的大区间。

仅看 contact sheet 无法确认持续时间，必须查看原视频。人工区间齐全后运行本脚本 --score。空白不会算作错误或正确；会保留未完成数量。除去模糊项的条件正确率、模糊项比例和核验覆盖应一起报告。

此包不含视频像素。geometry_metadata 若存在，包含原采样帧号和视频尺寸/FPS，可用于下一步提取真实视频帧、叠加原轨迹和绘制节点—边图。case_studies 是另一个明确按 QA 结果选择的案例包，不能拿它计算随机核验准确率。
"""
    (audit / "REVIEW_GUIDE.md").write_text(guide, encoding="utf-8")
    zip_folder(audit, out / "audit_context.zip")
    print("Random audit:", args.videos, "videos,", len(records), "claims; no QA answers/predictions used", flush=True)
    # Read answers only AFTER the independent audit selection and package are frozen.
    pred_paths = {
        "No Graph": base / "s15_graph_controls_v1/thg_no_graph/nextqa_thg_no_graph_test_8564.json",
        "Shuffled Graph": base / "s15_graph_controls_v1/thg_shuffled_graph/nextqa_thg_shuffled_graph_test_8564.json",
        "Matched Graph": base / "s14_identity_temporal_ablation_v1/thg_matched_graph/nextqa_thg_matched_graph_test_8564.json",
    }
    answers_path = base / "s00_frozen_manifest/nextqa_test_8564_answers.json"
    if all(path.is_file() for path in [answers_path, *pred_paths.values()]):
        import importlib.util
        spec = importlib.util.spec_from_file_location("review_s02", root / "scripts/nextqa/S02_score_nextqa.py")
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        answers, predictions = index(answers_path), {name: index(path) for name, path in pred_paths.items()}
        pools = defaultdict(list)
        for sid, row in manifest.items():
            if str(row["video_id"]) in videos:
                continue
            gold = scorer.normalize_gold(answers[sid])
            no = scorer.normalize_prediction(predictions["No Graph"][sid].get("prediction")) == gold
            matched = scorer.normalize_prediction(predictions["Matched Graph"][sid].get("prediction")) == gold
            category = "improved" if matched and not no else "regressed" if no and not matched else "both_correct" if matched else "both_wrong"
            pools[category].append(sid)
        case_rng, used, cases = random.Random(args.seed + 1), set(), []
        folder = out / "case_studies"
        for category in ("improved", "regressed", "both_correct", "both_wrong"):
            candidates = sorted(pools[category])
            case_rng.shuffle(candidates)
            count = 0
            for sid in candidates:
                row = dict(manifest[sid], sample_id=sid)
                video = str(row["video_id"])
                if video in used:
                    continue
                used.add(video)
                copy_context(root, folder, row, read(graph_root / f"{sid}.json"))
                cases.append(dict(row, case_category=category, gold=scorer.normalize_gold(answers[sid]),
                                  predictions={name: predictions[name][sid].get("prediction") for name in predictions}))
                count += 1
                if count >= 2:
                    break
        write(folder / "illustrative_cases.json", dict(selection="Up to two distinct videos per improved/regressed/both-correct/both-wrong stratum; audit videos excluded. Illustrative only, not an accuracy sample.", cases=cases))
        zip_folder(folder, out / "case_study_context.zip")
        print("Illustrative cases:", len(cases), dict(Counter(case["case_category"] for case in cases)), flush=True)
    else:
        print("Case study skipped: one or more QA prediction/answer files are unavailable. Random audit is ready.")
    print("Output:", out)


def score(args):
    root = args.project_root.resolve()
    out = args.output_root or root / "outputs/nextqa/s17_traceability_review_v1"
    predictions = {row["unit_id"]: row for row in read(out / "audit/predicted_claims.json")}
    path = args.review_csv or out / "audit/claim_review.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reviews = list(csv.DictReader(stream))
    if len(reviews) != len(predictions) or {row["unit_id"] for row in reviews} != predictions.keys():
        raise ValueError("Review IDs must match sampled claims exactly")
    identity, semantics, timing = Counter(), Counter(), Counter()
    by_type = defaultdict(Counter)
    ious, tracked, untracked = [], 0, 0
    for row in reviews:
        claim = predictions[row["unit_id"]]
        identity_value = row["identity_correct"].strip().lower()
        if not claim["reference_ids"] and identity_value in {"correct", "incorrect"}:
            raise ValueError(f"No explicit identity reference to evaluate: {row['unit_id']}; use na")
        tracked += len(claim["references_with_track_nodes"])
        untracked += len(claim["references_without_track_nodes"])
        for field, counts, allowed in (
            ("identity_correct", identity, {"correct", "incorrect", "uncertain", "na", ""}),
            ("semantic_support", semantics, {"supported", "unsupported", "uncertain", "na", ""}),
            ("time_reviewable", timing, {"yes", "no", "uncertain", "na", ""}),
        ):
            value = row[field].strip().lower()
            if value not in allowed:
                raise ValueError(f"Invalid {field} at {row['unit_id']}: {value}")
            counts[value or "pending"] += 1
        by_type[claim["claim"]["claim_type"]][row["semantic_support"].strip().lower() or "pending"] += 1
        predicted = claim["predicted_interval"]
        verdict = row["time_reviewable"].strip().lower()
        if predicted is not None and verdict == "yes":
            truth = interval({"start_ratio": row["gt_start_ratio"], "end_ratio": row["gt_end_ratio"]})
            if truth is None:
                raise ValueError(f"A valid independent GT interval is required: {row['unit_id']}")
            overlap = max(0, min(predicted[1], truth[1]) - max(predicted[0], truth[0]))
            union = predicted[1] - predicted[0] + truth[1] - truth[0] - overlap
            ious.append(overlap / union)
        elif predicted is not None and verdict == "no":
            ious.append(0.0)
        elif predicted is None and verdict in {"yes", "no"}:
            raise ValueError(f"Non-interval claim cannot receive interval IoU: {row['unit_id']}; use na")
    def rate(numerator, denominator):
        return 100 * numerator / denominator if denominator else None
    result = dict(sampled_claims=len(predictions), identity_verdict_counts=dict(identity),
        identity_accuracy_percent_among_determinate=rate(identity["correct"], identity["correct"] + identity["incorrect"]),
        semantic_verdict_counts=dict(semantics),
        semantic_support_percent_among_determinate=rate(semantics["supported"], semantics["supported"] + semantics["unsupported"]),
        temporal_verdict_counts=dict(timing), temporal_evaluated_intervals=len(ious),
        temporal_mean_iou=sum(ious) / len(ious) if ious else None,
        temporal_fraction_at_iou_0_5_percent=rate(sum(value >= 0.5 for value in ious), len(ious)),
        semantic_verdicts_by_claim_type={name: dict(counts) for name, counts in by_type.items()},
        reference_to_existing_track_node_coverage_percent=rate(tracked, tracked + untracked),
        tracked_reference_count=tracked, untracked_reference_count=untracked,
        scope="Report uncertainty/NA/pending counts with conditional rates. Node coverage is structural, not identity accuracy. Emotion/intent support is not latent-state ground truth. No population significance or recall claim.")
    write(out / "traceability_review_metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--videos", type=int, default=50)
    parser.add_argument("--claims-per-video", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--review-csv", type=Path)
    args = parser.parse_args()
    score(args) if args.score else prepare(args)


if __name__ == "__main__":
    main()
