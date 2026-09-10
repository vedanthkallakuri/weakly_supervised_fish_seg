"""Ablation — absolute-area blob filter (NOT in the final pipeline).

Removes connected components below ``min_area`` pixels, but never a frame's
largest blob. On the paper's final masks this changed global FG IoU by
< 0.0001 (the surviving noise specks are already too small to matter for a
pixel-weighted metric) — reported as a negative result, not adopted. Kept for
completeness / anyone wanting to re-check the threshold.

Usage:
    python scripts/ablation_filter_area.py <mask_root> <output_root> [min_area]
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

MIN_AREA_DEFAULT = 200


def main():
    mask_root = sys.argv[1]
    output_root = sys.argv[2]
    min_area = float(sys.argv[3]) if len(sys.argv) > 3 else MIN_AREA_DEFAULT

    with open(config.GT_FRAMES_JSON) as f:
        gt_frames_by_video = json.load(f)

    stats = {"processed": 0, "skipped": 0, "blobs_removed": 0, "frames_changed": 0}
    os.makedirs(output_root, exist_ok=True)

    for video, frames in sorted(gt_frames_by_video.items()):
        out_dir = os.path.join(output_root, video)
        os.makedirs(out_dir, exist_ok=True)
        for frame_stem in frames:
            mask_img = cv2.imread(os.path.join(mask_root, video, f"{frame_stem}.png"), cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                stats["skipped"] += 1
                continue
            mask = (mask_img > 127).astype(np.uint8)
            n_labels, labels, comp_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if n_labels - 1 <= 1:
                cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), mask_img)
                stats["processed"] += 1
                continue

            areas = [(k, comp_stats[k, cv2.CC_STAT_AREA]) for k in range(1, n_labels)]
            largest = max(areas, key=lambda kv: kv[1])[0]
            keep = [k for k, a in areas if k == largest or a >= min_area]
            removed = len(areas) - len(keep)
            if removed:
                stats["blobs_removed"] += removed
                stats["frames_changed"] += 1
                out_mask = (np.isin(labels, keep).astype(np.uint8) * 255)
            else:
                out_mask = mask_img
            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), out_mask)
            stats["processed"] += 1

    print("\nDone.")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  output: {output_root}")


if __name__ == "__main__":
    main()
