"""Stage 4 — candidate-mask selection (the 3-signal union).

For each scored frame, unions every LMPM++ candidate (of K=5) matched by ANY of
three independent signals:

  1. tracker-point containment  — a CoTracker-predicted point lands in the candidate
  2. bg-sub area overlap        — a median-background-subtraction silhouette covers
                                  >= OVERLAP_THRESHOLD of the candidate's area
  3. bg-sub + RAFT-flow midpoint — the tracker-free fallback point (selection_signals)
                                  lands in the candidate

If no candidate matches any signal, falls back to the largest-area candidate.

Usage:
    python scripts/05_select_candidates.py [lmpm_inference_root] [points_csv] [output_root]

Defaults (see fishseg/config.py):
    lmpm_inference_root = $FISHSEG_LMPM_INFERENCE
    points_csv          = assets/points_cotracker_pred_test.csv
    output_root         = $FISHSEG_RESULTS/04_selected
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
from fishseg.bgsub import get_bgs_masks  # noqa: E402
from fishseg.raft_flow import RaftFlow, compute_median_background, load_points_csv, read_frame  # noqa: E402
from fishseg.selection_signals import bgs_flow_midpoint, contains_any  # noqa: E402

OVERLAP_THRESHOLD = 0.3


def main():
    lmpm_inference_root = sys.argv[1] if len(sys.argv) > 1 else str(config.LMPM_INFERENCE_ROOT)
    points_csv = sys.argv[2] if len(sys.argv) > 2 else str(config.POINTS_PRED_TEST_CSV)
    output_root = sys.argv[3] if len(sys.argv) > 3 else str(config.RESULTS_ROOT / "04_selected")

    with open(config.GT_FRAMES_JSON) as f:
        gt_frames_by_video = json.load(f)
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

            # signal 1: tracker point containment
            tracker_pts = points_dict.get((video, frame_num), [])
            point_idx = set(k for k in range(5)
                            if cand_masks[k] is not None and tracker_pts
                            and contains_any(cand_masks[k], tracker_pts))

            # signal 2: bg-sub area overlap
            bgs_mask = get_bgs_masks(rgb, background) > 0
            overlap_idx = set()
            for k, m in enumerate(cand_masks):
                if m is None or bgs_mask.shape != m.shape:
                    continue
                area = m.sum()
                if area > 0 and np.logical_and(m, bgs_mask).sum() / area >= OVERLAP_THRESHOLD:
                    overlap_idx.add(k)

            # signal 3: bg-sub + flow midpoint containment
            midpoint_idx = set()
            midpoint = bgs_flow_midpoint(raft, video_path, frame_num, background)
            if midpoint is not None:
                midpoint_idx = set(k for k in range(5)
                                   if cand_masks[k] is not None
                                   and contains_any(cand_masks[k], [midpoint]))

            matching_idx = point_idx | overlap_idx | midpoint_idx

            n_signals = sum(bool(s) for s in (point_idx, overlap_idx, midpoint_idx))
            if n_signals >= 2:
                stats["multi_signal"] += 1
            elif point_idx:
                stats["point_only"] += 1
            elif overlap_idx:
                stats["overlap_only"] += 1
            elif midpoint_idx:
                stats["midpoint_only"] += 1

            if matching_idx:
                chosen = np.zeros_like(valid[0], dtype=bool)
                for k in matching_idx:
                    chosen = np.logical_or(chosen, cand_masks[k])
            else:
                stats["fallback_largest"] += 1
                areas = [m.sum() for m in valid]
                chosen = valid[int(np.argmax(areas))]

            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), (chosen.astype(np.uint8) * 255))
            stats["processed"] += 1

    print("\nDone.")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  output: {output_root}")


if __name__ == "__main__":
    main()
