"""Evaluation — global (pixel-weighted) and per-image foreground/background IoU.

Scores a mask directory laid out as ``<mask_root>/<video>/<video>_fNNNNNN.png``
against the DeepFish Segmentation ground truth, over the 96-frame / 25-video
leak-free subset in ``assets/test_segmentation_subset.csv``.

The headline number reported in the paper is **global foreground IoU**
(sum of intersections / sum of unions over all frames).

Usage:
    python scripts/eval_miou.py [mask_root]

Default mask_root = $FISHSEG_RESULTS/final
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
    """Rows of the subset CSV -> {'<stem>_fNNNNNN.png'}, dropping class=='empty'."""
    names = set()
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("classes", "").strip().lower() == "empty":
                continue
            frame = row.get("frames") or row["ID"].split("/", 1)[-1]
            names.add(frame + ".png")
    return names


def read_binary_mask(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return None if img is None else (img > 127)


def compute_iou(pred_root, gt_dir, csv_path):
    test_images = load_test_images(csv_path)

    gi_fg = gu_fg = gi_bg = gu_bg = 0
    per_fg, per_bg = [], []
    processed = missing_gt = missing_pred = shape_mismatch = 0

    for img_name in sorted(test_images):
        gt_path = os.path.join(gt_dir, img_name)
        if not os.path.exists(gt_path):
            missing_gt += 1
            continue
        video = img_name.rsplit("_f", 1)[0]
        pred_path = os.path.join(pred_root, video, img_name)
        if not os.path.exists(pred_path):
            missing_pred += 1
            print(f"[WARN] prediction missing: {img_name}")
            continue

        gt = read_binary_mask(gt_path)
        pred = read_binary_mask(pred_path)
        if gt is None or pred is None or gt.shape != pred.shape:
            shape_mismatch += 1
            continue

        inter_fg = int(np.logical_and(pred, gt).sum())
        union_fg = int(np.logical_or(pred, gt).sum())
        gi_fg += inter_fg
        gu_fg += union_fg
        per_fg.append(inter_fg / union_fg if union_fg else 1.0)

        pbg, gbg = np.logical_not(pred), np.logical_not(gt)
        inter_bg = int(np.logical_and(pbg, gbg).sum())
        union_bg = int(np.logical_or(pbg, gbg).sum())
        gi_bg += inter_bg
        gu_bg += union_bg
        per_bg.append(inter_bg / union_bg if union_bg else 1.0)
        processed += 1

    g_fg = gi_fg / gu_fg if gu_fg else 1.0
    g_bg = gi_bg / gu_bg if gu_bg else 1.0
    m_fg = float(np.mean(per_fg)) if per_fg else 0.0
    m_bg = float(np.mean(per_bg)) if per_bg else 0.0

    print(f"\nFrames scored : {processed}")
    if missing_gt or missing_pred or shape_mismatch:
        print(f"missing_gt={missing_gt} missing_pred={missing_pred} shape_mismatch={shape_mismatch}")
    print("=== Global IoU (pixel-weighted) ===")
    print(f"  FG: {g_fg:.6f}   BG: {g_bg:.6f}   Mean: {(g_fg + g_bg) / 2:.6f}")
    print("=== Per-image mIoU ===")
    print(f"  FG: {m_fg:.6f}   BG: {m_bg:.6f}   Mean: {(m_fg + m_bg) / 2:.6f}")
    return {"global_fg": g_fg, "global_bg": g_bg, "per_image_fg": m_fg, "per_image_bg": m_bg}


if __name__ == "__main__":
    mask_root = sys.argv[1] if len(sys.argv) > 1 else str(config.RESULTS_ROOT / "final")
    compute_iou(mask_root, str(config.GT_MASK_DIR), str(config.TEST_CSV))
