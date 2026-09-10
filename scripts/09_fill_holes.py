"""Stage 6c — interior hole filling (final stage).

``scipy.ndimage.binary_fill_holes`` per frame: fills any background region fully
enclosed inside a foreground blob (fins, glare, flow-threshold noise punching a
hole through a fish) without touching border-connected background and without
merging separate blobs. Only recovers area on already-correct blobs.

Usage:
    python scripts/09_fill_holes.py [mask_root] [output_root]
"""
import json
import os
import sys

import cv2
import numpy as np
from scipy import ndimage

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.isdir(os.path.join(_d, "fishseg")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)

from fishseg import config  # noqa: E402


def main():
    mask_root = sys.argv[1] if len(sys.argv) > 1 else str(config.RESULTS_ROOT / "06b_blob_count_filtered")
    output_root = sys.argv[2] if len(sys.argv) > 2 else str(config.RESULTS_ROOT / "final")

    with open(config.GT_FRAMES_JSON) as f:
        gt_frames_by_video = json.load(f)

    stats = {"processed": 0, "skipped": 0, "filled": 0, "unchanged": 0, "pixels_added": 0}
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

    print("\nDone.")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  output: {output_root}")


if __name__ == "__main__":
    main()
