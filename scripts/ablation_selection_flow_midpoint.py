"""Ablation — strict-priority selection: point, else bg-sub/flow midpoint, else largest.

The single-priority-chain predecessor of the 3-signal union used in phase 3
(``fishseg.postprocess.select_candidates``). Kept for the ablation table: the
OR-union of all three signals beat this strict fallback chain.

Usage:
    python scripts/ablation_select_flow_midpoint.py [lmpm_inference_root] [points_csv] [output_root]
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
from fishseg.raft_flow import RaftFlow, compute_median_background, load_points_csv  # noqa: E402
from fishseg.selection_signals import bgs_flow_midpoint, contains_any  # noqa: E402


def main():
    lmpm_root = sys.argv[1] if len(sys.argv) > 1 else str(config.LMPM_INFERENCE_ROOT)
    points_csv = sys.argv[2] if len(sys.argv) > 2 else str(config.POINTS_PRED_TEST_CSV)
    output_root = sys.argv[3] if len(sys.argv) > 3 else str(config.RESULTS_ROOT / "ablation_flow_midpoint")

    with open(config.GT_FRAMES_JSON) as f:
        gt_frames_by_video = json.load(f)
    points_dict = load_points_csv(points_csv)
    raft = RaftFlow()

    bg_cache = {}
    stats = {"point_hit": 0, "midpoint_hit": 0, "fallback_largest": 0, "skipped": 0}
    os.makedirs(output_root, exist_ok=True)

    for video, frames in sorted(gt_frames_by_video.items()):
        video_path = config.video_path_for(video)
        if video not in bg_cache:
            bg_cache[video] = compute_median_background(video_path)
        background = bg_cache[video]
        if background is None:
            continue
        out_dir = os.path.join(output_root, video)
        os.makedirs(out_dir, exist_ok=True)

        for frame_stem in frames:
            frame_num = int(frame_stem.rsplit("_f", 1)[1])
            cand_masks = []
            for k in range(5):
                p = os.path.join(lmpm_root, video, "0", f"candidate_{k}", f"{frame_stem}.png")
                m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                cand_masks.append(m > 127 if m is not None else None)
            valid = [m for m in cand_masks if m is not None]
            if not valid:
                stats["skipped"] += 1
                continue

            tracker_pts = points_dict.get((video, frame_num), [])
            matching = [k for k in range(5) if cand_masks[k] is not None and tracker_pts
                        and contains_any(cand_masks[k], tracker_pts)]
            if matching:
                stats["point_hit"] += 1
            else:
                mp = bgs_flow_midpoint(raft, video_path, frame_num, background)
                if mp is not None:
                    matching = [k for k in range(5) if cand_masks[k] is not None
                                and contains_any(cand_masks[k], [mp])]
                    if matching:
                        stats["midpoint_hit"] += 1

            if matching:
                chosen = np.zeros_like(valid[0], dtype=bool)
                for k in matching:
                    chosen = np.logical_or(chosen, cand_masks[k])
            else:
                stats["fallback_largest"] += 1
                chosen = valid[int(np.argmax([m.sum() for m in valid]))]

            cv2.imwrite(os.path.join(out_dir, f"{frame_stem}.png"), (chosen.astype(np.uint8) * 255))

    print("\nDone.")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  output: {output_root}")


if __name__ == "__main__":
    main()
