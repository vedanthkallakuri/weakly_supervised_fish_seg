"""Stage 6b — blob-count filter.

Uses the number of CoTracker-predicted points in a frame as the expected fish
count and keeps only that many connected components (largest-area first),
discarding the rest. Shrinks the false-positive area of wrong-location frames
and removes small spurious fragments (fins, reflections) elsewhere.

Never drops a frame's only blob (``keep_n = max(expected, 1)``).

Run AFTER stage 5 (refinement) and stage 6a (shape filter); running it earlier
scored lower in every ordering tested (see docs/REPRODUCTION.md).

Usage:
    python scripts/08_filter_blob_count.py [mask_root] [points_csv] [output_root]
"""
import csv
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


def load_point_counts(csv_path):
    counts = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            pts = row["points"].strip()
            counts[row["filename"]] = (pts.count(";") + 1) if pts else 0
    return counts


def main():
    mask_root = sys.argv[1] if len(sys.argv) > 1 else str(config.RESULTS_ROOT / "06a_shape_filtered")
    points_csv = sys.argv[2] if len(sys.argv) > 2 else str(config.POINTS_PRED_TEST_CSV)
    output_root = sys.argv[3] if len(sys.argv) > 3 else str(config.RESULTS_ROOT / "06b_blob_count_filtered")

    point_counts = load_point_counts(points_csv)
    with open(config.GT_FRAMES_JSON) as f:
        gt_frames_by_video = json.load(f)

    stats = {"processed": 0, "skipped": 0, "trimmed": 0, "unchanged": 0}
    os.makedirs(output_root, exist_ok=True)

    for video, frames in sorted(gt_frames_by_video.items()):
        out_dir = os.path.join(output_root, video)
        os.makedirs(out_dir, exist_ok=True)

        for frame_stem in frames:
            mask_path = os.path.join(mask_root, video, f"{frame_stem}.png")
            mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                stats["skipped"] += 1
                continue
            mask = (mask_img > 127).astype(np.uint8)

            keep_n = max(point_counts.get(f"{frame_stem}.png", 0), 1)
            n_labels, labels, comp_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            n_blobs = n_labels - 1

            if n_blobs <= keep_n:
                out_mask = mask_img
                stats["unchanged"] += 1
            else:
                areas = sorted(
                    ((k, comp_stats[k, cv2.CC_STAT_AREA]) for k in range(1, n_labels)),
                    key=lambda kv: kv[1], reverse=True)
                keep_labels = [k for k, _ in areas[:keep_n]]
                out_mask = (np.isin(labels, keep_labels).astype(np.uint8) * 255)
                stats["trimmed"] += 1

            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), out_mask)
            stats["processed"] += 1

    print("\nDone.")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  output: {output_root}")


if __name__ == "__main__":
    main()
