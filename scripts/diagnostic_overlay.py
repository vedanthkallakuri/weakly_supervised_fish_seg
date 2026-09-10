"""Diagnostic — TP/FP/FN overlay images for a mask directory.

Writes one image per scored frame: the RGB frame with true-positive (yellow),
false-positive (red), and false-negative (green) pixels, with per-frame IoU
baked into the filename so the worst frames sort to the top.

Usage:
    python scripts/diagnostic_overlay.py <mask_root> <output_dir>
"""
import csv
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


def load_test_images(csv_path):
    names = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("classes", "").strip().lower() == "empty":
                continue
            names.append((row.get("frames") or row["ID"].split("/", 1)[-1]) + ".png")
    return names


def main():
    mask_root = sys.argv[1]
    output_dir = sys.argv[2]
    os.makedirs(output_dir, exist_ok=True)

    rows = []
    for img_name in sorted(load_test_images(str(config.TEST_CSV))):
        video = img_name.rsplit("_f", 1)[0]
        gt = cv2.imread(os.path.join(str(config.GT_MASK_DIR), img_name), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(os.path.join(mask_root, video, img_name), cv2.IMREAD_GRAYSCALE)
        rgb = cv2.imread(os.path.join(str(config.RGB_DIR), img_name.replace(".png", ".jpg")))
        if gt is None or pred is None or rgb is None:
            print(f"[SKIP] missing data for {img_name}")
            continue
        gt, pred = gt > 127, pred > 127
        if gt.shape != pred.shape:
            pred = cv2.resize(pred.astype(np.uint8), (gt.shape[1], gt.shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0

        tp = np.logical_and(pred, gt)
        fp = np.logical_and(pred, ~gt)
        fn = np.logical_and(~pred, gt)
        union = np.logical_or(pred, gt).sum()
        iou = tp.sum() / union if union else 1.0
        rows.append((iou, img_name))

        overlay = rgb.copy()
        overlay[tp] = (0, 255, 255)   # yellow
        overlay[fp] = (0, 0, 255)     # red
        overlay[fn] = (0, 255, 0)     # green
        blended = cv2.addWeighted(rgb, 0.4, overlay, 0.6, 0)
        cv2.putText(blended, f"IoU={iou:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, f"{iou:.3f}_{img_name}"), blended)

    rows.sort()
    print(f"\nWrote {len(rows)} overlays to {output_dir}")
    print("Worst 10 by IoU:")
    for iou, name in rows[:10]:
        print(f"  {iou:.3f}  {name}")
    if rows:
        print(f"\nMean per-frame IoU: {np.mean([r[0] for r in rows]):.4f}")


if __name__ == "__main__":
    main()
