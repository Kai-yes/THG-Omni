import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import thg_paths as _thg

import os
import sys
import json
import math
import gc
import torch
from pathlib import Path
from collections import defaultdict, Counter

import cv2
import numpy as np

# =========================
# PATHS
# =========================
SAM3_PATH = str(_thg.SAM_SOURCE)
sys.path.insert(0, SAM3_PATH)

from sam3.model_builder import build_sam3_video_predictor

# =========================
# INPUT / OUTPUT
# =========================
INPUT_JSON = _thg.ROOT / 'outputs/sam3_prompts/full_sam3_lowres_samples.json'

VIDEO_ROOT = _thg.INTENT / 'videos'

OUTPUT_DIR = _thg.ROOT / 'outputs/sam3_grounding/full'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INDEX_OUTPUT_PATH = _thg.ROOT / 'outputs/sam3_grounding/full_sam3_grounding_index.json'

CHECKPOINT_PATH = str(_thg.SAM)

# =========================
# SAMPLING CONFIG
# =========================
FRAME_STEP = 1          # 每隔多少帧采样一次
MAX_FRAMES = 20          # 每个视频最多采样多少帧
MIN_TOTAL_FRAMES = 1

# =========================
# OBJECT FILTER CONFIG
# =========================
MIN_MASK_AREA_RATIO = 0.001      # mask 面积占整帧比例太小则删除
MAX_MASK_AREA_RATIO = 0.75       # 太大则删除
MIN_BBOX_AREA_RATIO = 0.002      # bbox 太小则删除
MAX_BBOX_AREA_RATIO = 0.85       # bbox 太大则删除
MIN_BOX_SIDE = 12                # bbox 边长下限
MAX_ASPECT_RATIO = 6.0           # bbox 过于细长则删除

# =========================
# SAME-FRAME DEDUP
# =========================
DEDUP_IOU_THRESH = 0.65
DEDUP_CONTAIN_THRESH = 0.75

# =========================
# TRACKING CONFIG
# =========================
TRACK_IOU_THRESH = 0.25
TRACK_CENTER_NORM_THRESH = 0.18
MAX_FRAME_GAP_STEPS = 2          # 允许最多跨几个采样步长继续接轨
MIN_TRACK_FRAMES = 2             # 轨迹最少出现帧数
MAX_TRACKS_PER_PROMPT = 2        # 每个 prompt 最多保留几个高质量轨迹

# =========================
# DEBUG
# =========================
DEBUG = False

# ============================================================
# CUDA memory cleanup
# ============================================================
def cleanup_cuda():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()





# ============================================================
# Basic geometry helpers
# ============================================================
def box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0

    area_a = box_area(a)
    area_b = box_area(b)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def containment_ratio(a, b):
    """
    返回 a 在 b 中的重叠比例（按 a 的面积归一化）
    """
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = box_area(a)
    if area_a <= 0:
        return 0.0
    return inter / area_a


def center_distance_norm(a, b, frame_w, frame_h):
    ca = center(a)
    cb = center(b)
    dx = (ca[0] - cb[0]) / max(frame_w, 1)
    dy = (ca[1] - cb[1]) / max(frame_h, 1)
    return math.sqrt(dx * dx + dy * dy)


# ============================================================
# Video frame sampling
# ============================================================
def sample_frame_indices(video_path, frame_step=FRAME_STEP, max_frames=MAX_FRAMES):
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if total_frames < MIN_TOTAL_FRAMES:
        return {
            "total_frames": total_frames,
            "fps": fps,
            "width": width,
            "height": height,
            "frame_indices": []
        }

    frame_indices = list(range(0, total_frames, frame_step))
    if not frame_indices:
        frame_indices = [0]

    if len(frame_indices) > max_frames:
        pick_ids = np.linspace(0, len(frame_indices) - 1, num=max_frames, dtype=int)
        frame_indices = [frame_indices[i] for i in pick_ids]

    frame_indices = sorted(list(set(frame_indices)))
    return {
        "total_frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "frame_indices": frame_indices
    }


# ============================================================
# Quality filter for one detection
# ============================================================
def is_good_detection(obj, frame_w, frame_h):
    x1, y1, x2, y2 = obj["bbox"]
    bw = x2 - x1
    bh = y2 - y1

    if bw < MIN_BOX_SIDE or bh < MIN_BOX_SIDE:
        return False

    mask_ratio = obj["mask_area_ratio"]
    bbox_ratio = obj["bbox_area_ratio"]

    if mask_ratio < MIN_MASK_AREA_RATIO or mask_ratio > MAX_MASK_AREA_RATIO:
        return False

    if bbox_ratio < MIN_BBOX_AREA_RATIO or bbox_ratio > MAX_BBOX_AREA_RATIO:
        return False

    aspect = max(bw / max(bh, 1e-6), bh / max(bw, 1e-6))
    if aspect > MAX_ASPECT_RATIO:
        return False

    return True


# ============================================================
# Same-frame dedup for one prompt
# ============================================================
def dedup_same_frame_objects(objects):
    """
    objects: list of obj dicts in the same frame and same prompt
    """
    if not objects:
        return []

    objects = sorted(objects, key=lambda x: x["mask_area"], reverse=True)
    kept = []

    for obj in objects:
        merged = False
        for idx, old in enumerate(kept):
            inter_iou = iou(obj["bbox"], old["bbox"])
            obj_in_old = containment_ratio(obj["bbox"], old["bbox"])
            old_in_obj = containment_ratio(old["bbox"], obj["bbox"])

            if (
                inter_iou >= DEDUP_IOU_THRESH
                or obj_in_old >= DEDUP_CONTAIN_THRESH
                or old_in_obj >= DEDUP_CONTAIN_THRESH
            ):
                # 保留更大的那个
                if obj["mask_area"] > old["mask_area"]:
                    kept[idx] = obj
                merged = True
                break

        if not merged:
            kept.append(obj)

    return kept


# ============================================================
# Extract SAM3 objects for one frame + one prompt
# ============================================================
def extract_objects_from_outputs(outputs, frame_idx, prompt, frame_w, frame_h):
    masks = outputs.get("out_binary_masks", [])
    obj_ids = outputs.get("out_obj_ids", [])
    scores = outputs.get("scores", None)  # 有则用，无则忽略

    frame_area = frame_w * frame_h
    objects = []

    for mask_index, mask in enumerate(masks):
        if mask is None:
            continue

        mask = mask.astype(np.uint8)
        ys, xs = np.where(mask > 0)

        if len(xs) == 0 or len(ys) == 0:
            continue

        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())

        if x2 <= x1 or y2 <= y1:
            continue

        bbox = [x1, y1, x2, y2]
        m_area = int(mask.sum())
        b_area = int(box_area(bbox))
        c = center(bbox)

        sam3_obj_id = None
        if isinstance(obj_ids, (list, tuple)) and mask_index < len(obj_ids):
            sam3_obj_id = obj_ids[mask_index]

        score = None
        if isinstance(scores, (list, tuple)) and mask_index < len(scores):
            try:
                score = float(scores[mask_index])
            except Exception:
                score = None

        obj = {
            "frame": int(frame_idx),
            "prompt": prompt,
            "bbox": bbox,
            "center": [round(c[0], 2), round(c[1], 2)],
            "mask_area": m_area,
            "bbox_area": b_area,
            "mask_area_ratio": round(m_area / max(frame_area, 1), 6),
            "bbox_area_ratio": round(b_area / max(frame_area, 1), 6),
            "sam3_obj_id": sam3_obj_id,
            "score": score,
        }

        if is_good_detection(obj, frame_w, frame_h):
            objects.append(obj)

    return objects


# ============================================================
# Track building
# ============================================================
def build_tracks(all_frame_objects, frame_indices, frame_w, frame_h):
    """
    all_frame_objects:
      {
        frame_idx: [obj, obj, ...]
      }
    """
    frame_pos = {f: i for i, f in enumerate(frame_indices)}
    all_tracks = []
    tracks_by_prompt = defaultdict(list)

    for frame_idx in frame_indices:
        objs = all_frame_objects.get(frame_idx, [])
        # 为了稳定性，先按面积从大到小
        objs = sorted(objs, key=lambda x: x["mask_area"], reverse=True)

        for obj in objs:
            prompt = obj["prompt"]
            candidate_tracks = tracks_by_prompt[prompt]

            best_track = None
            best_score = -1.0

            for tr in candidate_tracks:
                last_obj = tr["objects"][-1]
                last_frame = last_obj["frame"]

                gap_steps = frame_pos[frame_idx] - frame_pos[last_frame]
                if gap_steps <= 0 or gap_steps > MAX_FRAME_GAP_STEPS:
                    continue

                iou_val = iou(obj["bbox"], last_obj["bbox"])
                dist_val = center_distance_norm(obj["bbox"], last_obj["bbox"], frame_w, frame_h)

                if iou_val >= TRACK_IOU_THRESH or dist_val <= TRACK_CENTER_NORM_THRESH:
                    # 简单匹配分数
                    score = iou_val + max(0.0, 1.0 - dist_val / max(TRACK_CENTER_NORM_THRESH, 1e-6))
                    if score > best_score:
                        best_score = score
                        best_track = tr

            if best_track is None:
                new_track = {
                    "prompt": prompt,
                    "objects": [obj]
                }
                tracks_by_prompt[prompt].append(new_track)
                all_tracks.append(new_track)
            else:
                best_track["objects"].append(obj)

    return all_tracks


# ============================================================
# Track quality filtering
# ============================================================
def summarize_and_filter_tracks(all_tracks, sampled_frame_count):
    kept_tracks = []
    prompt_groups = defaultdict(list)

    for tr in all_tracks:
        objs = tr["objects"]
        frames = [x["frame"] for x in objs]
        mask_ratios = [x["mask_area_ratio"] for x in objs]
        bbox_ratios = [x["bbox_area_ratio"] for x in objs]

        summary = {
            "prompt": tr["prompt"],
            "objects": objs,
            "num_frames": len(frames),
            "first_frame": min(frames),
            "last_frame": max(frames),
            "coverage_ratio": round(len(frames) / max(sampled_frame_count, 1), 4),
            "mean_mask_area_ratio": round(float(np.mean(mask_ratios)), 6),
            "mean_bbox_area_ratio": round(float(np.mean(bbox_ratios)), 6),
            "quality_score": round(
                len(frames) + 5.0 * float(np.mean(mask_ratios)),
                6
            )
        }

        if summary["num_frames"] >= MIN_TRACK_FRAMES:
            prompt_groups[tr["prompt"]].append(summary)

    for prompt, tracks in prompt_groups.items():
        tracks = sorted(
            tracks,
            key=lambda x: (
                x["num_frames"],
                x["coverage_ratio"],
                x["mean_mask_area_ratio"],
                x["quality_score"]
            ),
            reverse=True
        )

        tracks = tracks[:MAX_TRACKS_PER_PROMPT]

        for rank, tr in enumerate(tracks, start=1):
            tr["track_name"] = f"{prompt}_{rank}"
            kept_tracks.append(tr)

    kept_tracks = sorted(
        kept_tracks,
        key=lambda x: (
            x["prompt"],
            -x["num_frames"],
            -x["coverage_ratio"]
        )
    )
    return kept_tracks


# ============================================================
# Build evidence text for downstream ablation
# ============================================================
def build_evidence_text(kept_tracks):
    if not kept_tracks:
        return "No reliable SAM3 person evidence was extracted."

    lines = []
    lines.append("Reliable SAM3 person-centric evidence:")
    for tr in kept_tracks:
        lines.append(
            f"- {tr['track_name']} (prompt={tr['prompt']}): "
            f"appears in {tr['num_frames']} sampled frames, "
            f"first_frame={tr['first_frame']}, last_frame={tr['last_frame']}, "
            f"coverage_ratio={tr['coverage_ratio']}, "
            f"mean_mask_area_ratio={tr['mean_mask_area_ratio']}."
        )

        frame_snippets = []
        for obj in tr["objects"][:8]:
            bbox = obj["bbox"]
            frame_snippets.append(
                f"frame {obj['frame']} bbox={bbox} center={obj['center']}"
            )
        if frame_snippets:
            lines.append("  Evidence frames: " + "; ".join(frame_snippets))

    return "\n".join(lines)


# ============================================================
# Process one sample
# ============================================================
def process_one_sample(predictor, sample):
    sample_id = sample["sample_id"]
    dataset = sample["dataset"]
    question = sample["question"]
    answer = sample["answer"]
    prompts = sample["sam3_prompts"]
    video_rel_path = sample["relative_video_path"]
    video_path = VIDEO_ROOT / video_rel_path

    result = {
        "sample_id": sample_id,
        "dataset": dataset,
        "question": question,
        "answer": answer,
        "video": video_rel_path,
        "video_abs_path": str(video_path),
        "sam3_prompts": prompts,
        "status": "ok",
        "error": "",
    }

    if not video_path.exists():
        result["status"] = "error"
        result["error"] = f"Video not found: {video_path}"
        return result

    # 采样信息
    video_info = sample_frame_indices(video_path)
    frame_indices = video_info["frame_indices"]

    result["video_meta"] = {
        "total_frames": video_info["total_frames"],
        "fps": video_info["fps"],
        "width": video_info["width"],
        "height": video_info["height"],
    }
    result["sampled_frame_indices"] = frame_indices

    if len(frame_indices) == 0:
        result["status"] = "error"
        result["error"] = "No sampled frames."
        return result

    frame_w = video_info["width"]
    frame_h = video_info["height"]

    # 开 session
    response = predictor.handle_request({
        "type": "start_session",
        "resource_path": str(video_path)
    })
    session_id = response["session_id"]

    raw_frame_objects = defaultdict(list)

    # 分帧+分prompt处理
    for frame_idx in frame_indices:
        for prompt in prompts:
            try:
                response = predictor.handle_request({
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": int(frame_idx),
                    "text": prompt
                })
                outputs = response["outputs"]

                if DEBUG:
                    print("=" * 80)
                    print("sample:", sample_id, "frame:", frame_idx, "prompt:", prompt)
                    print("output keys:", list(outputs.keys()))

                objects = extract_objects_from_outputs(
                    outputs=outputs,
                    frame_idx=frame_idx,
                    prompt=prompt,
                    frame_w=frame_w,
                    frame_h=frame_h,
                )
                raw_frame_objects[frame_idx].extend(objects)

            except Exception as e:
                print(f"[WARN] sample={sample_id}, frame={frame_idx}, prompt={prompt} failed: {e}")

    # 按 frame + prompt 做单帧去重
    deduped_frame_objects = {}
    for frame_idx in frame_indices:
        frame_objs = raw_frame_objects.get(frame_idx, [])
        prompt_groups = defaultdict(list)
        for obj in frame_objs:
            prompt_groups[obj["prompt"]].append(obj)

        kept = []
        for pmt, objs in prompt_groups.items():
            kept.extend(dedup_same_frame_objects(objs))

        deduped_frame_objects[frame_idx] = kept

    # tracking
    all_tracks = build_tracks(
        all_frame_objects=deduped_frame_objects,
        frame_indices=frame_indices,
        frame_w=frame_w,
        frame_h=frame_h
    )

    kept_tracks = summarize_and_filter_tracks(
        all_tracks=all_tracks,
        sampled_frame_count=len(frame_indices)
    )

    evidence_text = build_evidence_text(kept_tracks)

    # 统计
    raw_count = sum(len(v) for v in raw_frame_objects.values())
    dedup_count = sum(len(v) for v in deduped_frame_objects.values())

    frame_level_kept = defaultdict(list)
    for tr in kept_tracks:
        for obj in tr["objects"]:
            frame_level_kept[obj["frame"]].append({
                "track_name": tr["track_name"],
                "prompt": tr["prompt"],
                "bbox": obj["bbox"],
                "center": obj["center"],
                "mask_area": obj["mask_area"],
                "bbox_area": obj["bbox_area"],
                "mask_area_ratio": obj["mask_area_ratio"],
                "bbox_area_ratio": obj["bbox_area_ratio"],
                "sam3_obj_id": obj["sam3_obj_id"],
                "score": obj["score"],
            })

    result["stats"] = {
        "num_prompts": len(prompts),
        "num_sampled_frames": len(frame_indices),
        "raw_detection_count": raw_count,
        "dedup_detection_count": dedup_count,
        "num_tracks_before_filter": len(all_tracks),
        "num_tracks_after_filter": len(kept_tracks),
    }

    result["tracks"] = kept_tracks
    result["frame_level_evidence"] = {str(k): v for k, v in frame_level_kept.items()}
    result["sam3_evidence_text"] = evidence_text
    # ============================================================
    # Release SAM3 session and CUDA memory
    # ============================================================
    try:
        predictor.handle_request({
            "type": "close_session",
            "session_id": session_id
        })
    except Exception:
        pass

    cleanup_cuda()

    # 每个样本单独保存
    sample_out_path = OUTPUT_DIR / f"{sample_id}_sam3_person_grounding.json"
    with open(sample_out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    result["output_json"] = str(sample_out_path)
    return result


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 80)
    print("[INFO] Loading input json")
    print(INPUT_JSON)
    print("=" * 80)

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        samples = json.load(f)

    print(f"[INFO] total samples: {len(samples)}")
    print("[INFO] building SAM3 predictor...")
    predictor = build_sam3_video_predictor(checkpoint_path=CHECKPOINT_PATH)
    print("[INFO] SAM3 loaded")

    all_results = []
    ok_count = 0
    err_count = 0

    for idx, sample in enumerate(samples, start=1):
        print("\n" + "=" * 80)
        print(f"[INFO] Processing {idx}/{len(samples)}")
        print("sample_id:", sample["sample_id"])
        print("dataset:", sample["dataset"])
        print("video:", sample["relative_video_path"])
        print("prompts:", sample["sam3_prompts"])
        print("=" * 80)

        sample_out_path = OUTPUT_DIR / f"{sample['sample_id']}_sam3_person_grounding.json"
        if sample_out_path.exists():
            print("[SKIP] existing result:", sample_out_path)
            continue

        try:
            result = process_one_sample(predictor, sample)
            all_results.append(result)

            if result["status"] == "ok":
                ok_count += 1
                print("[OK] saved:", result.get("output_json", ""))
                print("[OK] tracks after filter:", result["stats"]["num_tracks_after_filter"])
            else:
                err_count += 1
                print("[ERROR]", result["error"])

        except Exception as e:
            cleanup_cuda()
            err_result = {
                "sample_id": sample.get("sample_id", ""),
                "dataset": sample.get("dataset", ""),
                "video": sample.get("relative_video_path", ""),
                "sam3_prompts": sample.get("sam3_prompts", []),
                "status": "error",
                "error": str(e),
            }
            all_results.append(err_result)
            err_count += 1
            print("[ERROR] sample failed:", e)

    summary = {
        "input_json": str(INPUT_JSON),
        "video_root": str(VIDEO_ROOT),
        "output_dir": str(OUTPUT_DIR),
        "config": {
            "checkpoint_path": CHECKPOINT_PATH,
            "frame_step": FRAME_STEP,
            "max_frames": MAX_FRAMES,
            "min_mask_area_ratio": MIN_MASK_AREA_RATIO,
            "max_mask_area_ratio": MAX_MASK_AREA_RATIO,
            "min_bbox_area_ratio": MIN_BBOX_AREA_RATIO,
            "max_bbox_area_ratio": MAX_BBOX_AREA_RATIO,
            "min_box_side": MIN_BOX_SIDE,
            "max_aspect_ratio": MAX_ASPECT_RATIO,
            "dedup_iou_thresh": DEDUP_IOU_THRESH,
            "dedup_contain_thresh": DEDUP_CONTAIN_THRESH,
            "track_iou_thresh": TRACK_IOU_THRESH,
            "track_center_norm_thresh": TRACK_CENTER_NORM_THRESH,
            "max_frame_gap_steps": MAX_FRAME_GAP_STEPS,
            "min_track_frames": MIN_TRACK_FRAMES,
            "max_tracks_per_prompt": MAX_TRACKS_PER_PROMPT,
        },
        "total_samples": len(samples),
        "ok_samples": ok_count,
        "error_samples": err_count,
        "results": all_results,
    }

    with open(INDEX_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("[OK] Batch SAM3 person grounding finished")
    print("=" * 80)
    print("Total samples:", len(samples))
    print("OK samples:", ok_count)
    print("Error samples:", err_count)
    print("Output dir:", OUTPUT_DIR)
    print("Index output:", INDEX_OUTPUT_PATH)


if __name__ == "__main__":
    main()
