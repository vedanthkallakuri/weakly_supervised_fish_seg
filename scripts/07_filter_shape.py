"""Stage 6a — shape filter (rod / thin-structure removal).

Removes thin, elongated connected components. A fish silhouette stays wide
relative to its length even when elongated; a submerged pole/mooring line is
uniformly thin along its whole length. Per blob, via ``cv2.minAreaRect`` (the
*rotated* box — the pole is rarely frame-aligned):

    aspect = long_side / short_side
    width  = short_side  (pixels)

A blob is removed only if BOTH ``aspect >= AR_THRESHOLD`` AND
``width <= WIDTH_THRESHOLD``. Thresholds were calibrated from this dataset's
blobs (see docs/REPRODUCTION.md): true fish blobs never exceed aspect ~5.5, and
above aspect 3 they are always >= 150px wide; every observed rod blob has
aspect >= 6.45 and width <= 98px. 6.0 / 130px sits in the middle of both gaps.

Run BEFORE the blob-count filter (08): a long rod can out-area the true fish,
so blob-count's keep-largest-N would otherwise keep the rod and drop the fish.

Usage:
    python scripts/07_filter_shape.py [mask_root] [output_root] [ar_threshold] [width_threshold]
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

AR_THRESHOLD_DEFAULT = 6.0
WIDTH_THRESHOLD_DEFAULT = 130.0
MIN_CONTOUR_AREA = 4


def main():
    mask_root = sys.argv[1] if len(sys.argv) > 1 else str(config.RESULTS_ROOT / "05_refined")
    output_root = sys.argv[2] if len(sys.argv) > 2 else str(config.RESULTS_ROOT / "06a_shape_filtered")
    ar_threshold = float(sys.argv[3]) if len(sys.argv) > 3 else AR_THRESHOLD_DEFAULT
    width_threshold = float(sys.argv[4]) if len(sys.argv) > 4 else WIDTH_THRESHOLD_DEFAULT

    with open(config.GT_FRAMES_JSON) as f:
        gt_frames_by_video = json.load(f)

    stats = {"processed": 0, "skipped": 0, "blobs_removed": 0,
             "frames_changed": 0, "frames_emptied": 0}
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

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            keep_mask = np.zeros_like(mask)
            frame_changed = False

            for cnt in contours:
                if cv2.contourArea(cnt) < MIN_CONTOUR_AREA:
                    cv2.drawContours(keep_mask, [cnt], -1, 1, thickness=cv2.FILLED)
                    continue
                (rw, rh) = cv2.minAreaRect(cnt)[1]
                if rw == 0 or rh == 0:
                    cv2.drawContours(keep_mask, [cnt], -1, 1, thickness=cv2.FILLED)
                    continue
                short, long_ = min(rw, rh), max(rw, rh)
                if long_ / short >= ar_threshold and short <= width_threshold:
                    stats["blobs_removed"] += 1
                    frame_changed = True
                    continue
                cv2.drawContours(keep_mask, [cnt], -1, 1, thickness=cv2.FILLED)

            if frame_changed:
                stats["frames_changed"] += 1
                if keep_mask.sum() == 0:
                    stats["frames_emptied"] += 1

            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), (keep_mask * 255))
            stats["processed"] += 1

    print("\nDone.")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  output: {output_root}")


if __name__ == "__main__":
    main()
