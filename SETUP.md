# Setup

## 1. This repo

```bash
conda create -n fishseg python=3.8 -y && conda activate fishseg
pip install -r requirements.txt
pip install -e .
```

## 2. Data — DeepFish

Download DeepFish (<https://alzayats.github.io/DeepFish/>). You need:

| path | used by |
|---|---|
| `DeepFish/Segmentation/images/valid/` | eval, diagnostic overlays |
| `DeepFish/Segmentation/masks/valid/`  | eval (ground truth) |
| `DeepFish/Localization/points.csv`    | phase 1 training supervision — a copy ships as `assets/points_localization.csv` |

Set `export DEEPFISH_ROOT=/path/to/DeepFish`.

### Per-video mp4 clips

The pipeline reads video frames from per-video `.mp4` files, not the DeepFish
image folders. These come from the DeepFish *video* release, chunked to one file
per clip (the original project used a `split_videos.py` helper). Point the two
directory env vars at them:

```bash
export FISHSEG_TEST_VIDEOS=/path/to/DeepFishVideos/test
export FISHSEG_TRAIN_VIDEOS=/path/to/DeepFishVideos/train
```

All 25 evaluation clips live under `FISHSEG_TEST_VIDEOS` except
`9892_acanthopagrus_palmaris.mp4`, which is under `FISHSEG_TRAIN_VIDEOS`
(handled by `SOURCE_OVERRIDE` in `fishseg/config.py`).

The 96-frame / 25-video leak-free evaluation subset is fixed and ships as
`assets/test_segmentation_subset.csv` + `assets/segtest_gt_frames.json`.

## 3. Upstream repo — CoTracker3  (phase 1 only)

```bash
git clone https://github.com/facebookresearch/co-tracker
cd co-tracker && pip install -e .
```

Apply the modification (adds hybrid GT/teacher supervision, a T==1 guard, and
fixes the annotation-path default):

```bash
cp /path/to/this/repo/third_party/cotracker/train_on_real_data.py .
# or, against a pinned checkout:  git apply third_party/cotracker/train_on_real_data.patch
```

Download CoTracker3's `baseline_offline.pth` into `co-tracker/checkpoints/`
(see their README). Then `export COTRACKER_ROOT=/path/to/co-tracker`.

## 4. Upstream repo — MeViS / LMPM++  (candidate-mask generation, between phases 2 and 3)

```bash
git clone https://github.com/henghuiding/MeViS
cd MeViS && pip install -r requirements.txt   # detectron2, etc.
```

Apply the modifications:

```bash
git apply /path/to/this/repo/third_party/mevis/mevis_lmpm.patch
```

They (a) register the `mevis_cotracker_pred*` datasets, (b) let
`train_net_lmpm.py` take the point CSVs via `LMPM_COTRACKER_POINTS_CSV` /
`LMPM_POINT_LABELS_CSV` env vars, and (c) make `evaluator.py` save the K=5
per-frame candidate masks (`candidate_0/`…`candidate_4/`) — the pipeline needs
those. Download the LMPM++ Swin-Tiny weights per the MeViS README. Then
`export MEVIS_ROOT=/path/to/MeViS`.

See `scripts/lmpm_inference.md` for the inference invocation.

## 5. LLM — phase 2 only

`export OPENAI_API_KEY=...` (uses `gpt-4o-mini`). Skip phase 2 entirely by using
the shipped `assets/meta_expressions.json`.

## Environment variables — summary

| var | default | needed for |
|---|---|---|
| `DEEPFISH_ROOT` | — | eval, overlays |
| `FISHSEG_TEST_VIDEOS` / `FISHSEG_TRAIN_VIDEOS` | — | phases 1, 3 |
| `FISHSEG_LMPM_INFERENCE` | `outputs/lmpm_inference` | phase 3 |
| `COTRACKER_ROOT` | — | phase 1 |
| `MEVIS_ROOT` | — | LMPM++ step |
| `OPENAI_API_KEY` | — | phase 2 |
| `FISHSEG_OUTPUTS` / `FISHSEG_RESULTS` | `outputs/`, `outputs/results/` | all |

Everything else is derived; override any individual path with the matching
`FISHSEG_*` var (see `fishseg/config.py`).
