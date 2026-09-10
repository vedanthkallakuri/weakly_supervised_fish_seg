"""Stage 5 — RAFT optical-flow refinement of the selected masks.

For each scored frame f, pairs it with f +/- FRAME_STRIDE, estimates the paired
frame's mask by translating mask_1 by the tracked-point displacement
(``translate_mask``), composites each frame with its mask over the median
background, runs RAFT between the two composites, and keeps only mask_1 pixels
whose flow magnitude exceeds ``threshold``.

Winning configuration (swept + bracketed — see docs/REPRODUCTION.md):
    threshold      = 0.12       (U-shaped curve, peak at 0.10-0.15)
    background     = median of the first 150 contiguous frames
    mask_2 estimate = tracker-displacement translation of mask_1
                      (NOT independent bg-subtraction — that scored 0.7726 here)

A per-frame RAFT magnitude cache (.npy) makes threshold re-sweeps cheap: only
the first run computes flow, the rest reuse the cache.

Usage:
    python scripts/06_refine_masks.py [selected_root] [points_csv] [output_root] \
                                      [threshold] [mag_cache_dir] [bg_num_frames]
"""
import json
import os
import sys

import cv2
import numpy as np

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.isdir(os.path.join(_d, "fishseg")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)

from fishseg import config  # noqa: E402
from fishseg.raft_flow import (  # noqa: E402
    FRAME_STRIDE, RaftFlow, compute_median_background_first_n,
    load_points_csv, mean_displacement, read_frame, translate_mask,
)

DEFAULT_THRESHOLD = 0.12
DEFAULT_BG_NUM_FRAMES = 150


def main():
    selected_root = sys.argv[1] if len(sys.argv) > 1 else str(config.RESULTS_ROOT / "04_selected")
    points_csv = sys.argv[2] if len(sys.argv) > 2 else str(config.POINTS_PRED_TEST_CSV)
    output_root = sys.argv[3] if len(sys.argv) > 3 else str(config.RESULTS_ROOT / "05_refined")
    threshold = float(sys.argv[4]) if len(sys.argv) > 4 else DEFAULT_THRESHOLD
    mag_cache_dir = sys.argv[5] if len(sys.argv) > 5 else os.path.join(output_root, "_magnitude_cache")
    bg_num_frames = int(sys.argv[6]) if len(sys.argv) > 6 else DEFAULT_BG_NUM_FRAMES

    with open(config.GT_FRAMES_JSON) as f:
        gt_frames_by_video = json.load(f)
    points_dict = load_points_csv(points_csv)
    raft = RaftFlow()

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
            mask_path = os.path.join(selected_root, video, f"{frame_stem}.png")
            mask_1_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_1_img is None:
                print(f"[SKIP frame] missing mask: {mask_path}")
                stats["skipped"] += 1
                continue
            mask_1 = mask_1_img > 127

            paired = None
            for cand in (frame_num + FRAME_STRIDE, frame_num - FRAME_STRIDE):
                if (video, cand) in points_dict:
                    paired = cand
                    break
            if paired is None:
                stats["skipped"] += 1
                cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), mask_1_img)
                continue

            disp = mean_displacement(points_dict, video, frame_num, paired)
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

            mag_cache_path = os.path.join(mag_cache_dir, video, f"{frame_stem}.npy")
            if os.path.exists(mag_cache_path):
                magnitude = np.load(mag_cache_path).astype(np.float32)
            else:
                mask_2 = translate_mask(mask_1_img, dx, dy) > 0
                norm_1 = mask_1.astype(np.uint8)[:, :, np.newaxis]
                norm_2 = mask_2.astype(np.uint8)[:, :, np.newaxis]
                warped_1 = (frame_1 * norm_1 + (1 - norm_1) * background).astype(np.uint8)
                warped_2 = (frame_2 * norm_2 + (1 - norm_2) * background).astype(np.uint8)
                magnitude = raft.magnitude(warped_1, warped_2)
                os.makedirs(os.path.dirname(mag_cache_path), exist_ok=True)
                np.save(mag_cache_path, magnitude.astype(np.float16))

            refined = (mask_1 & (magnitude > threshold)).astype(np.uint8) * 255
            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), refined)
            stats["processed"] += 1

    print(f"\nDone. processed={stats['processed']} skipped={stats['skipped']}")
    print(f"  output: {output_root}")


if __name__ == "__main__":
    main()
