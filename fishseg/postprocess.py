"""Phase 3 — optical-flow / background-subtraction post-processing.

One module, five steps, chained by :func:`run_pipeline`:

    1. select_candidates   3-signal union over LMPM++'s K=5 candidate masks
                           (tracked point / bg-sub overlap / bg-sub+flow midpoint)
    2. refine_masks        RAFT optical flow between background-composited frame
                           pairs prunes non-moving false-positive pixels
    3. filter_shape        drop thin elongated blobs (submerged pole / mooring line)
    4. filter_blob_count   keep only (#tracked points) largest connected components
    5. fill_holes          fill enclosed interior holes

Steps 3-5 are the structural clean-ups added to lift foreground IoU; they share
this phase because they operate on the same motion-refined masks and need no new
inputs. See docs/REPRODUCTION.md for the per-step contribution and the
calibration of every threshold.

Every function takes an input mask dir and writes a new one; every threshold
defaults to the value used in the paper. Import and call them individually, or
run the whole phase with :func:`run_pipeline` / ``scripts/phase3_postprocess.py``.
"""
import csv
import json
import os

import cv2
import numpy as np
from scipy import ndimage

from fishseg import config
from fishseg.bgsub import get_bgs_masks
from fishseg.raft_flow import (
    FRAME_STRIDE, RaftFlow, compute_median_background, compute_median_background_first_n,
    load_points_csv, mean_displacement, read_frame, translate_mask,
)
from fishseg.selection_signals import bgs_flow_midpoint, contains_any

# ---- calibrated constants (see docs/REPRODUCTION.md) -------------------------
OVERLAP_THRESHOLD = 0.3        # step 1: bg-sub area fraction of a candidate
REFINE_THRESHOLD = 0.12        # step 2: RAFT flow-magnitude threshold
REFINE_BG_FRAMES = 150         # step 2: background = median of first N frames
SHAPE_AR_THRESHOLD = 6.0       # step 3: long/short axis ratio
SHAPE_WIDTH_THRESHOLD = 130.0  # step 3: short axis, pixels
SHAPE_MIN_AREA = 4             # step 3: ignore sub-speck contours


def _gt_frames():
    with open(config.GT_FRAMES_JSON) as f:
        return json.load(f)


def _point_counts(points_csv):
    counts = {}
    with open(points_csv, newline="") as f:
        for row in csv.DictReader(f):
            pts = row["points"].strip()
            counts[row["filename"]] = (pts.count(";") + 1) if pts else 0
    return counts


# ============================================================ step 1: selection
def select_candidates(lmpm_inference_root, points_csv, output_root):
    """3-signal union of LMPM++ candidates; fallback = largest-area candidate."""
    gt_frames_by_video = _gt_frames()
    points_dict = load_points_csv(points_csv)
    raft = RaftFlow()

    bg_cache = {}
    stats = {"processed": 0, "skipped": 0, "fallback_largest": 0,
             "point_only": 0, "overlap_only": 0, "midpoint_only": 0, "multi_signal": 0}
    os.makedirs(output_root, exist_ok=True)

    for video, frames in sorted(gt_frames_by_video.items()):
        video_path = config.video_path_for(video)
        if video not in bg_cache:
            bg_cache[video] = compute_median_background(video_path)
        background = bg_cache[video]
        if background is None:
            print(f"[SKIP video] no background for {video}")
            continue
        out_dir = os.path.join(output_root, video)
        os.makedirs(out_dir, exist_ok=True)

        for frame_stem in frames:
            frame_num = int(frame_stem.rsplit("_f", 1)[1])
            rgb = read_frame(video_path, frame_num)
            if rgb is None:
                stats["skipped"] += 1
                continue

            cand_masks = []
            for k in range(5):
                p = os.path.join(lmpm_inference_root, video, "0", f"candidate_{k}", f"{frame_stem}.png")
                m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                cand_masks.append(m > 127 if m is not None else None)
            valid = [m for m in cand_masks if m is not None]
            if not valid:
                stats["skipped"] += 1
                continue

            tracker_pts = points_dict.get((video, frame_num), [])
            point_idx = {k for k in range(5) if cand_masks[k] is not None and tracker_pts
                         and contains_any(cand_masks[k], tracker_pts)}

            bgs_mask = get_bgs_masks(rgb, background) > 0
            overlap_idx = set()
            for k, m in enumerate(cand_masks):
                if m is None or bgs_mask.shape != m.shape:
                    continue
                area = m.sum()
                if area > 0 and np.logical_and(m, bgs_mask).sum() / area >= OVERLAP_THRESHOLD:
                    overlap_idx.add(k)

            midpoint_idx = set()
            midpoint = bgs_flow_midpoint(raft, video_path, frame_num, background)
            if midpoint is not None:
                midpoint_idx = {k for k in range(5) if cand_masks[k] is not None
                                and contains_any(cand_masks[k], [midpoint])}

            matching = point_idx | overlap_idx | midpoint_idx
            n_sig = sum(bool(s) for s in (point_idx, overlap_idx, midpoint_idx))
            if n_sig >= 2:
                stats["multi_signal"] += 1
            elif point_idx:
                stats["point_only"] += 1
            elif overlap_idx:
                stats["overlap_only"] += 1
            elif midpoint_idx:
                stats["midpoint_only"] += 1

            if matching:
                chosen = np.zeros_like(valid[0], dtype=bool)
                for k in matching:
                    chosen = np.logical_or(chosen, cand_masks[k])
            else:
                stats["fallback_largest"] += 1
                chosen = valid[int(np.argmax([m.sum() for m in valid]))]

            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), (chosen.astype(np.uint8) * 255))
            stats["processed"] += 1

    _report("select_candidates", stats, output_root)
    return output_root


# ========================================================= step 2: RAFT refine
def refine_masks(selected_root, points_csv, output_root,
                 threshold=REFINE_THRESHOLD, bg_num_frames=REFINE_BG_FRAMES,
                 mag_cache_dir=None):
    """Keep only selected-mask pixels whose composited-frame RAFT flow > threshold."""
    gt_frames_by_video = _gt_frames()
    points_dict = load_points_csv(points_csv)
    raft = RaftFlow()
    mag_cache_dir = mag_cache_dir or os.path.join(output_root, "_magnitude_cache")

    bg_cache = {}
    stats = {"processed": 0, "skipped": 0}
    os.makedirs(output_root, exist_ok=True)

    for video, frames in sorted(gt_frames_by_video.items()):
        video_path = config.video_path_for(video)
        if video not in bg_cache:
            bg_cache[video] = compute_median_background_first_n(video_path, num_frames=bg_num_frames)
        background = bg_cache[video]
        if background is None:
            print(f"[SKIP video] no background for {video}")
            continue
        out_dir = os.path.join(output_root, video)
        os.makedirs(out_dir, exist_ok=True)

        for frame_stem in frames:
            frame_num = int(frame_stem.rsplit("_f", 1)[1])
            mask_1_img = cv2.imread(os.path.join(selected_root, video, f"{frame_stem}.png"), cv2.IMREAD_GRAYSCALE)
            if mask_1_img is None:
                stats["skipped"] += 1
                continue
            mask_1 = mask_1_img > 127

            paired = next((c for c in (frame_num + FRAME_STRIDE, frame_num - FRAME_STRIDE)
                           if (video, c) in points_dict), None)
            disp = mean_displacement(points_dict, video, frame_num, paired) if paired is not None else None
            if disp is None:
                stats["skipped"] += 1
                cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), mask_1_img)
                continue
            dx, dy = disp

            frame_1 = read_frame(video_path, frame_num)
            frame_2 = read_frame(video_path, paired)
            if frame_1 is None or frame_2 is None:
                stats["skipped"] += 1
                cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), mask_1_img)
                continue

            mag_path = os.path.join(mag_cache_dir, video, f"{frame_stem}.npy")
            if os.path.exists(mag_path):
                magnitude = np.load(mag_path).astype(np.float32)
            else:
                mask_2 = translate_mask(mask_1_img, dx, dy) > 0
                n1 = mask_1.astype(np.uint8)[:, :, None]
                n2 = mask_2.astype(np.uint8)[:, :, None]
                warped_1 = (frame_1 * n1 + (1 - n1) * background).astype(np.uint8)
                warped_2 = (frame_2 * n2 + (1 - n2) * background).astype(np.uint8)
                magnitude = raft.magnitude(warped_1, warped_2)
                os.makedirs(os.path.dirname(mag_path), exist_ok=True)
                np.save(mag_path, magnitude.astype(np.float16))

            refined = (mask_1 & (magnitude > threshold)).astype(np.uint8) * 255
            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), refined)
            stats["processed"] += 1

    _report("refine_masks", stats, output_root)
    return output_root


# ======================================================= step 3: shape filter
def filter_shape(mask_root, output_root,
                 ar_threshold=SHAPE_AR_THRESHOLD, width_threshold=SHAPE_WIDTH_THRESHOLD):
    """Remove blobs that are both very elongated and narrow (rod / mooring line)."""
    stats = {"processed": 0, "skipped": 0, "blobs_removed": 0, "frames_changed": 0, "frames_emptied": 0}
    os.makedirs(output_root, exist_ok=True)

    for video, frames in sorted(_gt_frames().items()):
        out_dir = os.path.join(output_root, video)
        os.makedirs(out_dir, exist_ok=True)
        for frame_stem in frames:
            mask_img = cv2.imread(os.path.join(mask_root, video, f"{frame_stem}.png"), cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                stats["skipped"] += 1
                continue
            mask = (mask_img > 127).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            keep = np.zeros_like(mask)
            changed = False
            for cnt in contours:
                if cv2.contourArea(cnt) < SHAPE_MIN_AREA:
                    cv2.drawContours(keep, [cnt], -1, 1, thickness=cv2.FILLED)
                    continue
                (rw, rh) = cv2.minAreaRect(cnt)[1]
                if rw == 0 or rh == 0:
                    cv2.drawContours(keep, [cnt], -1, 1, thickness=cv2.FILLED)
                    continue
                short, long_ = min(rw, rh), max(rw, rh)
                if long_ / short >= ar_threshold and short <= width_threshold:
                    stats["blobs_removed"] += 1
                    changed = True
                    continue
                cv2.drawContours(keep, [cnt], -1, 1, thickness=cv2.FILLED)
            if changed:
                stats["frames_changed"] += 1
                if keep.sum() == 0:
                    stats["frames_emptied"] += 1
            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), (keep * 255))
            stats["processed"] += 1

    _report("filter_shape", stats, output_root)
    return output_root


# =================================================== step 4: blob-count filter
def filter_blob_count(mask_root, points_csv, output_root):
    """Keep only (#tracked points, min 1) largest connected components per frame."""
    counts = _point_counts(points_csv)
    stats = {"processed": 0, "skipped": 0, "trimmed": 0, "unchanged": 0}
    os.makedirs(output_root, exist_ok=True)

    for video, frames in sorted(_gt_frames().items()):
        out_dir = os.path.join(output_root, video)
        os.makedirs(out_dir, exist_ok=True)
        for frame_stem in frames:
            mask_img = cv2.imread(os.path.join(mask_root, video, f"{frame_stem}.png"), cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                stats["skipped"] += 1
                continue
            mask = (mask_img > 127).astype(np.uint8)
            keep_n = max(counts.get(f"{frame_stem}.png", 0), 1)
            n_labels, labels, comp_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if n_labels - 1 <= keep_n:
                out_mask = mask_img
                stats["unchanged"] += 1
            else:
                areas = sorted(((k, comp_stats[k, cv2.CC_STAT_AREA]) for k in range(1, n_labels)),
                               key=lambda kv: kv[1], reverse=True)
                out_mask = (np.isin(labels, [k for k, _ in areas[:keep_n]]).astype(np.uint8) * 255)
                stats["trimmed"] += 1
            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), out_mask)
            stats["processed"] += 1

    _report("filter_blob_count", stats, output_root)
    return output_root


# ========================================================= step 5: hole filling
def fill_holes(mask_root, output_root):
    """Fill background regions fully enclosed inside a foreground blob."""
    stats = {"processed": 0, "skipped": 0, "filled": 0, "unchanged": 0, "pixels_added": 0}
    os.makedirs(output_root, exist_ok=True)

    for video, frames in sorted(_gt_frames().items()):
        out_dir = os.path.join(output_root, video)
        os.makedirs(out_dir, exist_ok=True)
        for frame_stem in frames:
            mask_img = cv2.imread(os.path.join(mask_root, video, f"{frame_stem}.png"), cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                stats["skipped"] += 1
                continue
            mask = mask_img > 127
            filled = ndimage.binary_fill_holes(mask)
            added = int(filled.sum() - mask.sum())
            if added > 0:
                stats["filled"] += 1
                stats["pixels_added"] += added
            else:
                stats["unchanged"] += 1
            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), (filled.astype(np.uint8) * 255))
            stats["processed"] += 1

    _report("fill_holes", stats, output_root)
    return output_root


# ==================================================================== driver
def run_pipeline(lmpm_inference_root=None, points_csv=None, results_root=None):
    """Run all five steps in order; returns the final mask directory."""
    lmpm_inference_root = lmpm_inference_root or str(config.LMPM_INFERENCE_ROOT)
    points_csv = points_csv or str(config.POINTS_PRED_TEST_CSV)
    results_root = results_root or str(config.RESULTS_ROOT)

    d1 = os.path.join(results_root, "1_selected")
    d2 = os.path.join(results_root, "2_flow_refined")
    d3 = os.path.join(results_root, "3_shape_filtered")
    d4 = os.path.join(results_root, "4_blob_count_filtered")
    final = os.path.join(results_root, "final")

    select_candidates(lmpm_inference_root, points_csv, d1)
    refine_masks(d1, points_csv, d2)
    filter_shape(d2, d3)             # BEFORE blob-count: a rod can out-area the fish
    filter_blob_count(d3, points_csv, d4)
    fill_holes(d4, final)

    print(f"\n=== phase 3 complete -> {final} ===")
    print("run  python scripts/eval_miou.py  to score it")
    return final


def _report(name, stats, output_root):
    print(f"\n[{name}]")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  output: {output_root}")
