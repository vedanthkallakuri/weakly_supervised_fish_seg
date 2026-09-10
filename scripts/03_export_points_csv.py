"""Stage 1c — export tracked trajectories to the pipeline's points CSV.

Samples each video's trajectory every ``FRAME_STRIDE`` frames, rescales points
from the tracker's 512x384 working resolution back to the source video
resolution, and writes ``filename,points`` rows (``points`` = ``x,y;x,y;...``).

The shipped ``assets/points_cotracker_pred_test.csv`` is exactly this file for
the paper's fine-tuned checkpoint — regenerate it here to reproduce from your
own trained tracker.

Usage:
    python scripts/03_export_points_csv.py [traj_dir] [output_csv]

    traj_dir    default: $FISHSEG_OUTPUTS/tracker_trajectories
    output_csv  default: $FISHSEG_OUTPUTS/points_cotracker_pred_test.csv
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


def video_resolution(stem):
    cap = cv2.VideoCapture(config.video_path_for(stem))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def export_video(traj_dir, stem):
    tracks = np.load(os.path.join(traj_dir, f"{stem}_tracks.npy"))  # [T, N, 2] resized coords
    T = tracks.shape[0]
    W, H = video_resolution(stem)
    scale = np.array([config.TARGET_W / W, config.TARGET_H / H])
    rows = []
    for frame_num in range(0, T, config.FRAME_STRIDE):
        pts = tracks[frame_num] / scale
        points_str = ";".join(f"{int(round(x))},{int(round(y))}" for x, y in pts)
        rows.append((f"{stem}_f{frame_num:06d}.png", points_str))
    return rows


def main():
    traj_dir = sys.argv[1] if len(sys.argv) > 1 else str(config.OUTPUTS / "tracker_trajectories")
    output_csv = sys.argv[2] if len(sys.argv) > 2 else str(config.OUTPUTS / "points_cotracker_pred_test.csv")

    all_rows = []
    for stem in config.EVAL_VIDEOS:
        all_rows.extend(export_video(traj_dir, stem))
    all_rows.sort(key=lambda r: r[0])

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "points"])
        w.writerows(all_rows)

    print(f"Wrote {len(all_rows)} rows across {len(config.EVAL_VIDEOS)} videos -> {output_csv}")


if __name__ == "__main__":
    main()
