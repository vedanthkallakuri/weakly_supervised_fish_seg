# Weakly Supervised Fish Segmentation through Point-Supervised Tracking and Motion-Informed Language

**Vedanth Kallakuri, Katherine A. Skinner** — University of Michigan

Code for the paper. The pipeline turns a **single manual point click per fish**
into full segmentation masks on unlabeled underwater video, with no
segmentation supervision at any stage.

## Method — three phases

| phase | what it does | script |
|---|---|---|
| **1. Point-supervised tracking** | fine-tune CoTracker3 on the sparse DeepFish *Localization* clicks, then propagate one seed click per fish through every frame of each clip → a points CSV | `scripts/phase1_track.py` |
| **2. Motion-informed language** | turn each trajectory into a short referring expression (static position for single-frame clips, positional motion for multi-frame clips) with an LLM | `scripts/phase2_language.py` |
| **3. Optical-flow / background-subtraction post-processing** | consume LMPM++'s K=5 language-conditioned candidate masks and produce the final segmentation: 3-signal candidate selection → RAFT flow refinement → structural clean-up (thin-structure, blob-count, hole-fill filters) | `scripts/phase3_postprocess.py` |

Between phases 2 and 3, LMPM++ (MeViS) consumes the phase-2 expressions and
emits the candidate masks — that's an off-the-shelf model run in its own repo,
documented in [`scripts/lmpm_inference.md`](scripts/lmpm_inference.md).

```
seed click ──▶ [1] CoTracker3 tracking ──▶ points CSV
                                              │
             ┌────────────────────────────────┘
             ▼
       [2] LLM referring expression ──▶ LMPM++ (external) ──▶ K=5 candidate masks
                                                                   │
             ┌─────────────────────────────────────────────────────┘
             ▼
       [3] select ▶ RAFT flow refine ▶ shape filter ▶ blob-count filter ▶ hole fill ──▶ final masks
```

## Results

Foreground **global (pixel-weighted) IoU** on a leak-free 25-video / 96-frame
subset of the DeepFish *Segmentation* test split — the paper's headline metric.

| phase-3 step | FG global IoU | BG global IoU | mean |
|---|---:|---:|---:|
| candidate selection | 0.8063 | — | — |
| + RAFT flow refinement | 0.8179 | 0.9920 | 0.9049 |
| + shape filter | 0.8343 | 0.9928 | 0.9136 |
| + blob-count filter | 0.8347 | 0.9929 | 0.9138 |
| + hole fill  (**final**) | **0.8347** | **0.9929** | **0.9138** |

`python scripts/eval_miou.py` reproduces this from the mask directory. LMPM++
inference is mildly non-deterministic (~0.03–0.04 FG IoU run-to-run), so a fresh
end-to-end run can shift the absolute numbers slightly; the step-by-step deltas
are stable. Full configuration, every threshold sweep, and what did **not** work:
[`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

## Layout

```
fishseg/                  shared library
  config.py                 all paths + constants (env-overridable)
  raft_flow.py              RAFT / median-background / trajectory primitives
  bgsub.py                  median background subtraction -> rough silhouette
  selection_signals.py      candidate-selection signal functions
  postprocess.py            phase 3: the five steps as functions + run_pipeline()
scripts/
  phase1_track.py           phase 1  (subcommands: train | infer)
  phase2_language.py        phase 2
  lmpm_inference.md         the external LMPM++ step (how to run it)
  phase3_postprocess.py     phase 3  (thin driver over fishseg.postprocess)
  eval_miou.py              FG/BG global + per-image IoU
  diagnostic_overlay.py     TP/FP/FN overlays, worst-first
  ablation_selection_flow_midpoint.py   a selection variant from the ablations
assets/                   small reproduction artifacts (seed clicks, GT frame list,
                          final points CSV, final language expressions, eval subset CSV)
third_party/              modified upstream files (CoTracker3, MeViS/LMPM++) + patches
docs/                     PIPELINE.md, REPRODUCTION.md, cotracker_training_config.json
```

## Install

```bash
conda create -n fishseg python=3.8 -y && conda activate fishseg
pip install -r requirements.txt
pip install -e .
```

Phases 1 and the LMPM++ step also need the two upstream repos (CoTracker3,
MeViS/LMPM++) with the `third_party/` modifications applied — see
[`SETUP.md`](SETUP.md). Phase 3 and evaluation run from this repo alone.

## Reproduce the final masks (phase 3 only)

The shipped `assets/points_cotracker_pred_test.csv` and
`assets/meta_expressions.json` are the exact phase-1 / phase-2 outputs for the
paper's model, so phase 3 reproduces with no training or LLM calls. You need:
a DeepFish checkout, the 25 evaluation videos as mp4, and an LMPM++ inference
directory with the K=5 candidates saved.

```bash
export DEEPFISH_ROOT=/path/to/DeepFish
export FISHSEG_TEST_VIDEOS=/path/to/DeepFishVideos/test
export FISHSEG_TRAIN_VIDEOS=/path/to/DeepFishVideos/train
export FISHSEG_LMPM_INFERENCE=/path/to/lmpm/output/.../inference

python scripts/phase3_postprocess.py      # -> outputs/results/{1_selected .. final}/
python scripts/eval_miou.py               # scores outputs/results/final/
```

End-to-end (all three phases): [`docs/PIPELINE.md`](docs/PIPELINE.md).

## Fine-tuned tracker

No checkpoint is distributed — `scripts/phase1_track.py train` reproduces it
from CoTracker3's `baseline_offline.pth` and the DeepFish Localization clicks
(`assets/points_localization.csv`), ~5000 steps. Exact hyperparameters:
[`docs/cotracker_training_config.json`](docs/cotracker_training_config.json) and
[`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) §1 (including the two data-leak
exclusions).

## Citation

```bibtex
@inproceedings{kallakuri2026weakly,
  title     = {Weakly Supervised Fish Segmentation through Point-Supervised Tracking and Motion-Informed Language},
  author    = {Kallakuri, Vedanth and Skinner, Katherine A.},
  year      = {2026}
}
```

## Acknowledgements

Built on [CoTracker3](https://github.com/facebookresearch/co-tracker),
[MeViS / LMPM](https://github.com/henghuiding/MeViS),
[RAFT](https://github.com/princeton-vl/RAFT) (via `torchvision`), and the
[DeepFish](https://alzayats.github.io/DeepFish/) dataset. Modified upstream
files are in `third_party/` under their original licenses.

## License

MIT — see [`LICENSE`](LICENSE). CoTracker3 (redistributed modified in
`third_party/`) is CC BY-NC 4.0; that file keeps its non-commercial terms.
