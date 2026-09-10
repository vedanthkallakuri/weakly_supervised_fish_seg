"""Stage 1a — fine-tune CoTracker3 (offline) on the DeepFish point-click data.

This is a thin wrapper around the (modified) ``train_on_real_data.py`` that
ships in ``third_party/cotracker/`` — copy that file into your CoTracker3
checkout first (see third_party/README.md), then run this.

What the wrapper does:
  * excludes the two leaked training clips (whole-video and chunk-overlap) from
    the training pool by patching ``os.listdir`` for the train-video directory
  * pins ``--csv_annotations_path`` to the DeepFish Localization point CSV
    (``assets/points_localization.csv``) — the upstream default drifted to a
    non-existent file, which silently skipped every batch
  * sets the hyperparameters from the paper: sequence_len 60, limit_samples 58
    (full leak-free pool), model_stride 4 (unchanged — baked into the restore
    checkpoint's backbone), lr 1e-4, 5000 steps, save every 50

Env vars (see fishseg/config.py):
    COTRACKER_ROOT        your CoTracker3 checkout (must contain train_on_real_data.py)
    FISHSEG_TRAIN_VIDEOS  directory of per-video training mp4s

Usage:
    python scripts/01_train_cotracker.py [restore_ckpt] [out_ckpt_dir]

    restore_ckpt  default: $COTRACKER_ROOT/checkpoints/baseline_offline.pth
    out_ckpt_dir  default: $COTRACKER_ROOT/checkpoints/fish_finetuned
"""
import os
import runpy
import sys

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.isdir(os.path.join(_d, "fishseg")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)

from fishseg import config  # noqa: E402

EXCLUDE = {
    "9892_acanthopagrus_palmaris.mp4",                                       # whole-video leak
    "7117_Lutjanus_a_testclip_far_away_short_chunk_000000_000100.mp4",       # chunk-overlap leak
}


def main():
    cotracker_root = str(config.COTRACKER_ROOT)
    train_dir = os.path.abspath(str(config.TRAIN_VIDEO_DIR))
    restore_ckpt = sys.argv[1] if len(sys.argv) > 1 else "./checkpoints/baseline_offline.pth"
    out_ckpt_dir = sys.argv[2] if len(sys.argv) > 2 else "./checkpoints/fish_finetuned"

    train_script = os.path.join(cotracker_root, "train_on_real_data.py")
    if not os.path.isfile(train_script):
        sys.exit(f"train_on_real_data.py not found in COTRACKER_ROOT={cotracker_root}\n"
                 f"Copy third_party/cotracker/train_on_real_data.py there first.")

    _orig_listdir = os.listdir

    def patched_listdir(path="."):
        files = _orig_listdir(path)
        if os.path.abspath(path) == train_dir:
            files = [f for f in files if f not in EXCLUDE]
        return files

    os.listdir = patched_listdir
    os.chdir(cotracker_root)

    sys.argv = [
        "train_on_real_data.py",
        "--batch_size", "1",
        "--num_workers", "4",
        "--num_steps", "5000",
        "--ckpt_path", out_ckpt_dir,
        "--model_name", "cotracker_three",
        "--save_freq", "50",
        "--sequence_len", "60",
        "--traj_per_sample", "256",
        "--save_every_n_epoch", "10",
        "--model_stride", "4",
        "--dataset_root", str(config.TRAIN_VIDEO_DIR),
        "--num_nodes", "1",
        "--real_data_splits", "0",
        "--num_virtual_tracks", "64",
        "--mixed_precision",
        "--random_frame_rate",
        "--restore_ckpt", restore_ckpt,
        "--lr", "0.0001",
        "--real_data_filter_sift",
        "--validate_at_start",
        "--offline_model",
        "--limit_samples", "58",
        "--skip_eval",
        "--csv_annotations_path", str(config.POINTS_LOCALIZATION_CSV),
    ]
    runpy.run_path("train_on_real_data.py", run_name="__main__")


if __name__ == "__main__":
    main()
