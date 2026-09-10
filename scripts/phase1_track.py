"""Phase 1 — point-supervised tracking.

Fine-tune CoTracker3 (offline) on the sparse DeepFish Localization point clicks,
then run the fine-tuned tracker on the 25 evaluation videos to turn one seed
click per fish into a dense per-frame trajectory, exported as the pipeline's
points CSV.

Subcommands:

    python scripts/phase1_track.py train [restore_ckpt] [out_ckpt_dir]
        Fine-tune. Needs a CoTracker3 checkout at $COTRACKER_ROOT with
        third_party/cotracker/train_on_real_data.py copied in (see SETUP.md).
        Excludes the two leaked training clips; pins --csv_annotations_path to
        assets/points_localization.csv; sequence_len 60, limit_samples 58,
        model_stride 4, lr 1e-4, 5000 steps.

    python scripts/phase1_track.py infer <checkpoint> [out_csv]
        Track the seed clicks (assets/seed_points.csv) through every eval video
        and write filename,points rows every FRAME_STRIDE frames.
        out_csv default: $FISHSEG_OUTPUTS/points_cotracker_pred_test.csv
        (the shipped assets/points_cotracker_pred_test.csv is this file for the
        paper's checkpoint — you can skip phase 1 entirely and use that).
"""
import csv
import json
import os
import runpy
import sys
from pathlib import Path

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.isdir(os.path.join(_d, "fishseg")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)

from fishseg import config  # noqa: E402

LEAKED_TRAIN_CLIPS = {
    "9892_acanthopagrus_palmaris.mp4",                                    # whole-video leak
    "7117_Lutjanus_a_testclip_far_away_short_chunk_000000_000100.mp4",    # chunk-overlap leak
}


# ------------------------------------------------------------------- train
def train(argv):
    cotracker_root = str(config.COTRACKER_ROOT)
    train_dir = os.path.abspath(str(config.TRAIN_VIDEO_DIR))
    restore_ckpt = argv[0] if len(argv) > 0 else "./checkpoints/baseline_offline.pth"
    out_ckpt_dir = argv[1] if len(argv) > 1 else "./checkpoints/fish_finetuned"

    train_script = os.path.join(cotracker_root, "train_on_real_data.py")
    if not os.path.isfile(train_script):
        sys.exit(f"train_on_real_data.py not found in COTRACKER_ROOT={cotracker_root}\n"
                 f"Copy third_party/cotracker/train_on_real_data.py there first (SETUP.md).")

    _orig_listdir = os.listdir

    def patched_listdir(path="."):
        files = _orig_listdir(path)
        if os.path.abspath(path) == train_dir:
            files = [f for f in files if f not in LEAKED_TRAIN_CLIPS]
        return files

    os.listdir = patched_listdir
    os.chdir(cotracker_root)
    sys.argv = [
        "train_on_real_data.py",
        "--batch_size", "1", "--num_workers", "4", "--num_steps", "5000",
        "--ckpt_path", out_ckpt_dir, "--model_name", "cotracker_three",
        "--save_freq", "50", "--sequence_len", "60", "--traj_per_sample", "256",
        "--save_every_n_epoch", "10", "--model_stride", "4",
        "--dataset_root", str(config.TRAIN_VIDEO_DIR), "--num_nodes", "1",
        "--real_data_splits", "0", "--num_virtual_tracks", "64",
        "--mixed_precision", "--random_frame_rate",
        "--restore_ckpt", restore_ckpt, "--lr", "0.0001",
        "--real_data_filter_sift", "--validate_at_start", "--offline_model",
        "--limit_samples", "58", "--skip_eval",
        "--csv_annotations_path", str(config.POINTS_LOCALIZATION_CSV),
    ]
    runpy.run_path("train_on_real_data.py", run_name="__main__")


# ------------------------------------------------------------------- infer
def _load_seed(video_stem):
    with open(config.SEED_POINTS_CSV) as f:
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
            pts = [tuple(float(v) for v in pair.split(",")) for pair in points_str.split(";")] if points_str else []
            return frame_num, pts
    raise KeyError(f"no seed for {video_stem} in {config.SEED_POINTS_CSV}")


def infer(argv):
    if not argv:
        sys.exit("usage: phase1_track.py infer <checkpoint> [out_csv]")
    checkpoint = argv[0]
    out_csv = argv[1] if len(argv) > 1 else str(config.OUTPUTS / "points_cotracker_pred_test.csv")

    import cv2
    import numpy as np
    import torch
    from torchvision.io import read_video

    sys.path.insert(0, str(config.COTRACKER_ROOT))
    from cotracker.models.build_cotracker import build_cotracker

    model = build_cotracker(checkpoint=checkpoint, offline=True, window_len=60).cuda().eval()

    rows = []
    for stem in config.EVAL_VIDEOS:
        video_path = config.video_path_for(stem)
        query_frame, points = _load_seed(stem)
        print(f"[{stem}] seed frame={query_frame} points={points}")

        rgbs, _, _ = read_video(str(video_path), output_format="TCHW", pts_unit="sec")
        T, _, H, W = rgbs.shape
        sx, sy = config.TARGET_W / W, config.TARGET_H / H

        rgbs_r = torch.stack([
            torch.from_numpy(cv2.resize(rgbs[i].permute(1, 2, 0).numpy(),
                                        (config.TARGET_W, config.TARGET_H),
                                        interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1)
            for i in range(T)
        ]).cuda()
        queries = torch.tensor([[query_frame, x * sx, y * sy] for x, y in points],
                               dtype=torch.float32).cuda()[None]

        with torch.no_grad():
            tracks = model(rgbs_r[None], queries)[0][0].cpu().numpy()  # [T, N, 2] resized coords

        for frame_num in range(0, T, config.FRAME_STRIDE):
            pts = tracks[frame_num] / np.array([sx, sy])
            rows.append((f"{stem}_f{frame_num:06d}.png",
                         ";".join(f"{int(round(x))},{int(round(y))}" for x, y in pts)))

    rows.sort(key=lambda r: r[0])
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "points"])
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows across {len(config.EVAL_VIDEOS)} videos -> {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "infer"):
        sys.exit(__doc__)
    {"train": train, "infer": infer}[sys.argv[1]](sys.argv[2:])
