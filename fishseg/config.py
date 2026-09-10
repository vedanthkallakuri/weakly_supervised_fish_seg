"""Central path / constant configuration for the whole pipeline.

Every path below can be overridden with an environment variable (the name in
``_env_path(...)``). The defaults assume:

  * the DeepFish dataset unpacked at ``$DEEPFISH_ROOT``
  * per-video mp4 clips (produced by DeepFishVideos / ``split_videos.py``) under
    ``$FISHSEG_TEST_VIDEOS`` and ``$FISHSEG_TRAIN_VIDEOS``
  * pipeline outputs written under ``<repo>/outputs/``

Small artifacts that ship with the repo (seed points, GT frame list, the final
language expressions, the evaluation subset CSV) live in ``<repo>/assets/`` and
need no configuration.

See ``SETUP.md`` for how to obtain each external dependency.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS = REPO_ROOT / "assets"


def _env_path(var: str, default) -> Path:
    return Path(os.environ.get(var, str(default)))


# ------------------------------------------------------------- external datasets
# DeepFish root (contains Segmentation/, Localization/, Classification/, ...).
DEEPFISH_ROOT = _env_path("DEEPFISH_ROOT", "/PATH/TO/DeepFish")

# Per-video mp4 clips. All 25 evaluation videos are under TEST_VIDEO_DIR except
# one (9892_acanthopagrus_palmaris), whose clip sits under TRAIN_VIDEO_DIR —
# see SOURCE_OVERRIDE / video_path_for().
TEST_VIDEO_DIR = _env_path("FISHSEG_TEST_VIDEOS", "/PATH/TO/DeepFishVideos/test")
TRAIN_VIDEO_DIR = _env_path("FISHSEG_TRAIN_VIDEOS", "/PATH/TO/DeepFishVideos/train")
SOURCE_OVERRIDE = {"9892_acanthopagrus_palmaris": str(TRAIN_VIDEO_DIR)}

# Upstream repos — only needed for the stages that call into them
# (stage 1 = CoTracker3, stage 3 = MeViS/LMPM++).
COTRACKER_ROOT = _env_path("COTRACKER_ROOT", "/PATH/TO/co-tracker")
MEVIS_ROOT = _env_path("MEVIS_ROOT", "/PATH/TO/MeViS")

# ----------------------------------------------------------- ground truth / eval
GT_MASK_DIR = _env_path("FISHSEG_GT_MASKS", DEEPFISH_ROOT / "Segmentation" / "masks" / "valid")
RGB_DIR = _env_path("FISHSEG_RGB", DEEPFISH_ROOT / "Segmentation" / "images" / "valid")
# 96-frame / 25-video leak-free evaluation subset (ships in assets/).
TEST_CSV = _env_path("FISHSEG_TEST_CSV", ASSETS / "test_segmentation_subset.csv")

# --------------------------------------------------------- repo-bundled assets
GT_FRAMES_JSON = _env_path("FISHSEG_GT_FRAMES", ASSETS / "segtest_gt_frames.json")
SEED_POINTS_CSV = ASSETS / "seed_points.csv"
POINTS_LOCALIZATION_CSV = ASSETS / "points_localization.csv"
POINTS_PRED_TEST_CSV = ASSETS / "points_cotracker_pred_test.csv"
META_EXPRESSIONS_JSON = ASSETS / "meta_expressions.json"

# ----------------------------------------------------------------- pipeline I/O
OUTPUTS = _env_path("FISHSEG_OUTPUTS", REPO_ROOT / "outputs")
LMPM_INFERENCE_ROOT = _env_path("FISHSEG_LMPM_INFERENCE", OUTPUTS / "lmpm_inference")
RESULTS_ROOT = _env_path("FISHSEG_RESULTS", OUTPUTS / "results")
CHECKPOINT_DIR = _env_path("FISHSEG_CHECKPOINTS", REPO_ROOT / "checkpoints")

# ---------------------------------------------------------------------- constants
FRAME_STRIDE = 10           # sparse GT-annotation stride in the DeepFish videos
TARGET_H, TARGET_W = 384, 512   # CoTracker inference resolution for point extraction

# The 25 evaluation videos, in a fixed order (used by the stage-1 scripts).
EVAL_VIDEOS = [
    "7117_Chaetodon_vagabundus_3",
    "7117_Lutjanus_a_testclip_far_away_short",
    "7117_Lutjanus_argentimaculatus_adult_2",
    "7398_F2",
    "7398_F6",
    "7482_F2",
    "7482_F3",
    "7585_F3",
    "7585_F4",
    "7623_F2",
    "9852_Acanthopagrus_palmaris",
    "9852_Lutjanus_russellii_EJP",
    "9862_Acanthopagrus_palmaris",
    "9866_acanthopagrus_and_caranx",
    "9866_acanthopagrus_palmaris",
    "9870_Gerres",
    "9892_Acanthopagrus_palmaris_2",
    "9892_Caranx",
    "9892_acanthopagrus_palmaris",
    "9894_Amniataba_caudivittatus",
    "9894_gerres",
    "9894_lutjanus_johnii",
    "9898_Acanthopagrus_palmaris",
    "9908_Acanthopagrus_palmaris",
    "9908_Epinephelus",
]


def video_path_for(video: str) -> str:
    """Absolute path to ``<video>.mp4``, honoring SOURCE_OVERRIDE."""
    base = SOURCE_OVERRIDE.get(video, str(TEST_VIDEO_DIR))
    return str(Path(base) / f"{video}.mp4")
