"""Stage 1b — run the fine-tuned tracker on the 25 evaluation videos.

For each video, seeds CoTracker3 with the manual point click(s) from
``assets/seed_points.csv`` at that video's query frame and tracks them through
the whole clip, saving per-video trajectory arrays.

Requires a CoTracker3 checkout importable as ``cotracker`` (``pip install -e .``
in $COTRACKER_ROOT), plus the fine-tuned checkpoint from stage 1a.

Usage:
    python scripts/02_extract_points.py <checkpoint_path> [out_traj_dir]

    out_traj_dir default: $FISHSEG_OUTPUTS/tracker_trajectories
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.io import read_video

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.isdir(os.path.join(_d, "fishseg")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)

from fishseg import config  # noqa: E402

sys.path.insert(0, str(config.COTRACKER_ROOT))
from cotracker.models.build_cotracker import build_cotracker  # noqa: E402


def load_seed(seed_csv, video_stem):
    with open(seed_csv) as f:
        for line in f:
            line = line.strip()
            if not line or "," not in line:
                continue
            fname, points_str = line.split(",", 1)
            points_str = points_str.strip().strip('"')
            stem, frame_part = fname.rsplit("_f", 1)
            if stem != video_stem:
                continue
            frame_num = int(frame_part.split(".")[0])
            pts = []
            if points_str:
                for pair in points_str.split(";"):
                    x, y = pair.split(",")
                    pts.append((float(x), float(y)))
            return frame_num, pts
    raise KeyError(f"no seed for {video_stem} in {seed_csv}")


def main():
    checkpoint_path = sys.argv[1]
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else config.OUTPUTS / "tracker_trajectories"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_cotracker(checkpoint=checkpoint_path, offline=True, window_len=60).cuda().eval()

    for video_stem in config.EVAL_VIDEOS:
        video_path = config.video_path_for(video_stem)
        query_frame, points = load_seed(config.SEED_POINTS_CSV, video_stem)
        print(f"[{video_stem}] seed frame={query_frame} points={points}")

        rgbs, _, _ = read_video(str(video_path), output_format="TCHW", pts_unit="sec")
        T, C, H, W = rgbs.shape
        scale_x, scale_y = config.TARGET_W / W, config.TARGET_H / H

        rgbs_r = torch.stack([
            torch.from_numpy(
                cv2.resize(rgbs[i].permute(1, 2, 0).numpy(), (config.TARGET_W, config.TARGET_H),
                           interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1)
            for i in range(T)
        ]).cuda()

        queries = torch.tensor(
            [[query_frame, x * scale_x, y * scale_y] for x, y in points],
            dtype=torch.float32).cuda()[None]

        with torch.no_grad():
            tracks, visibility, confidence = model(rgbs_r[None], queries)[:3]

        tracks_np = tracks[0].cpu().numpy()
        np.save(out_dir / f"{video_stem}_tracks.npy", tracks_np)
        np.save(out_dir / f"{video_stem}_visibility.npy", visibility[0].cpu().numpy())
        np.save(out_dir / f"{video_stem}_confidence.npy", confidence[0].cpu().numpy())
        np.save(out_dir / f"{video_stem}_gt_points.npy", np.array(points))

        with open(out_dir / f"{video_stem}_meta.json", "w") as f:
            json.dump({"num_frames": int(T), "num_points": len(points),
                       "query_frame": query_frame, "orig_width": int(W),
                       "orig_height": int(H), "tracks_shape": list(tracks_np.shape)}, f, indent=2)
        print(f"  -> {tracks_np.shape}")

    print(f"\nAll {len(config.EVAL_VIDEOS)} videos done -> {out_dir}")


if __name__ == "__main__":
    main()
