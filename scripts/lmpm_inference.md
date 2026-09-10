# LMPM++ (MeViS) inference — candidate-mask generation

The step between phase 2 (language) and phase 3 (post-processing).

Run this inside your **patched** MeViS checkout (`third_party/mevis/mevis_lmpm.patch`
applied — see `SETUP.md` §4), not from this repo.

## 1. Place the language expressions where the dataset registration expects them

The patch registers `mevis_cotracker_pred` pointing at
`datasets/mevis/cotracker_pred/`:

```bash
mkdir -p $MEVIS_ROOT/datasets/mevis/cotracker_pred
cp /path/to/this/repo/assets/meta_expressions.json \
   $MEVIS_ROOT/datasets/mevis/cotracker_pred/meta_expressions.json
# JPEGImages/ under cotracker_pred/ = the DeepFish video frames for the 25 eval
# videos, standard MeViS layout (<video>/<frame>.jpg)
```

## 2. Run inference

```bash
cd $MEVIS_ROOT
export LMPM_COTRACKER_POINTS_CSV=/path/to/this/repo/assets/points_cotracker_pred_test.csv
export LMPM_POINT_LABELS_CSV=/path/to/DeepFish/Localization/points.csv

python train_net_lmpm.py \
    --config-file configs/lmpm_SWIN_bs8.yaml \
    --eval-only \
    MODEL.WEIGHTS weights/lmpm_swin_tiny.pth \
    DATASETS.TEST '("mevis_cotracker_pred",)' \
    OUTPUT_DIR output/mevis/cotracker_pred
```

## 3. Result

`output/mevis/cotracker_pred/inference/<video>/0/` contains, per scored frame:

* `<frame>.png`           — LMPM++'s own top-1 mask
* `candidate_0/`…`candidate_4/<frame>.png` — the K=5 ranked candidate masks
* `score.txt`             — the 5 candidate scores

Point this repo at it:

```bash
export FISHSEG_LMPM_INFERENCE=$MEVIS_ROOT/output/mevis/cotracker_pred/inference
```

then continue with `scripts/phase3_postprocess.py`.

> The paper's run used `DATASETS.TEST '("mevis_cotracker_pred_hparam_v1",)'` with
> the expressions at `datasets/mevis/cotracker_pred_hparam_v1/`. Any of the
> registered `mevis_cotracker_pred*` names work — they differ only in which
> `meta_expressions.json` they read; all share the same `JPEGImages/`.
