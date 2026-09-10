# Weakly Supervised Fish Segmentation through Point-Supervised Tracking and Motion-Informed Language

**Vedanth Kallakuri, Katherine A. Skinner** — University of Michigan

Code for the paper. The pipeline turns a **single manual point click per fish**
into full segmentation masks on unlabeled underwater video, with no
segmentation supervision at any stage:

1. **Point-supervised tracking** — a CoTracker3 model, fine-tuned on the sparse
   DeepFish *Localization* click annotations, propagates the seed click through
   every frame of a clip.
2. **Motion-informed language** — the tracked trajectory is turned into a short
   natural-language referring expression (position for single-frame clips,
   positional motion for multi-frame clips) by an LLM.
3. **Language-conditioned candidates** — LMPM++ (MeViS) consumes the expression
   and emits K=5 candidate mask tubes per clip.
4. **Signal-based selection** — candidates are unioned by a 3-signal vote
   (tracked-point containment, background-subtraction overlap, background-sub +
   optical-flow midpoint).
5. **Optical-flow refinement** — RAFT flow between background-composited frame
   pairs prunes non-moving false-positive pixels.
6. **Structural post-processing** — shape (thin-structure), blob-count, and
   hole-filling filters clean the final masks.

Evaluation is **foreground global (pixel-weighted) IoU** on a leak-free
25-video / 96-frame subset of the DeepFish *Segmentation* test split.

## Results

| stage | output | FG global IoU | BG global IoU | mean |
|---|---|---:|---:|---:|
| 4 — candidate selection | `04_selected/` | 0.8063 | — | — |
| 5 — RAFT refinement | `05_refined/` | 0.8179 | 0.9920 | 0.9049 |
| 6a — shape filter | `06a_shape_filtered/` | 0.8343 | 0.9928 | 0.9136 |
| 6b — blob-count filter | `06b_blob_count_filtered/` | 0.8347 | 0.9929 | 0.9138 |
| 6c — hole fill (final) | `final/` | **0.8347** | **0.9929** | **0.9138** |

`scripts/eval_miou.py` reproduces these numbers from the mask directories.
Note: LMPM++ inference is mildly non-deterministic (~0.03–0.04 FG IoU
run-to-run), so absolute numbers can shift slightly with a fresh stage-3 run;
the stage-by-stage *deltas* are stable. See [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)
for the full configuration, sweeps, and what did **not** work.

## Repository layout

```
fishseg/                 shared library (paths config, RAFT/bg-sub primitives, selection signals)
scripts/
  01_train_cotracker.py    stage 1a  fine-tune CoTracker3
  02_extract_points.py     stage 1b  track seed clicks through the 25 eval videos
  03_export_points_csv.py  stage 1c  trajectories -> points CSV
  04_generate_expressions.py stage 2 tracked points -> LLM referring expressions
  05_select_candidates.py  stage 4  3-signal candidate-mask union
  06_refine_masks.py       stage 5  RAFT optical-flow refinement
  07_filter_shape.py       stage 6a thin-structure (rod/mooring-line) removal
  08_filter_blob_count.py  stage 6b keep expected-fish-count largest blobs
  09_fill_holes.py         stage 6c fill enclosed interior holes  (final masks)
  eval_miou.py             foreground/background global + per-image IoU
  diagnostic_overlay.py    TP/FP/FN overlays, sorted worst-first
  ablation_*.py            variants reported in the paper's ablations
assets/                  small reproduction artifacts (seed points, GT frame list,
                         final points CSV, final language expressions, eval subset CSV)
third_party/             the modified upstream files (CoTracker3, MeViS/LMPM++) + patches
checkpoints/             (empty) — see checkpoints/README.md for the fine-tuned model
docs/                    PIPELINE.md (method) and REPRODUCTION.md (full config + sweeps)
```

## Installation

```bash
conda create -n fishseg python=3.8 -y && conda activate fishseg
pip install -r requirements.txt
pip install -e .            # makes `import fishseg` work from anywhere
```

Stages 1 and 3 additionally need the two upstream repos on your machine
(CoTracker3 and MeViS/LMPM++) with the modifications in `third_party/` applied —
see [`SETUP.md`](SETUP.md). Stages 4–6 and evaluation run from this repo alone
(plus `torch`, `torchvision`, `opencv`, `scipy`).

## Reproducing the final masks

If you only want to reproduce stages 4–6 (selection onward), you need:

* the DeepFish *Segmentation* test images + masks (`$DEEPFISH_ROOT`)
* the 25 evaluation videos as mp4 (`$FISHSEG_TEST_VIDEOS`, `$FISHSEG_TRAIN_VIDEOS`)
* an LMPM++ inference output directory with the K=5 candidates saved
  (`$FISHSEG_LMPM_INFERENCE`) — produced by stage 3, or request ours

```bash
export DEEPFISH_ROOT=/path/to/DeepFish
export FISHSEG_TEST_VIDEOS=/path/to/DeepFishVideos/test
export FISHSEG_TRAIN_VIDEOS=/path/to/DeepFishVideos/train
export FISHSEG_LMPM_INFERENCE=/path/to/lmpm/output/.../inference

python scripts/05_select_candidates.py      # -> outputs/results/04_selected/
python scripts/06_refine_masks.py           # -> outputs/results/05_refined/
python scripts/07_filter_shape.py           # -> outputs/results/06a_shape_filtered/
python scripts/08_filter_blob_count.py      # -> outputs/results/06b_blob_count_filtered/
python scripts/09_fill_holes.py             # -> outputs/results/final/
python scripts/eval_miou.py                 # prints FG/BG global + per-image IoU
```

The shipped `assets/points_cotracker_pred_test.csv` and
`assets/meta_expressions.json` are the exact stage-1 / stage-2 outputs for the
paper's model, so stages 4–6 reproduce without retraining or LLM calls.

Full end-to-end (stages 1–6) is in [`docs/PIPELINE.md`](docs/PIPELINE.md).

## Pretrained checkpoint

The fine-tuned CoTracker3 checkpoint (~305 MB) is not in git — see
[`checkpoints/README.md`](checkpoints/README.md) for the download.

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
[DeepFish](https://alzayats.github.io/DeepFish/) dataset. Modified files from
the first two are in `third_party/` with their original licenses.

## License

MIT — see [`LICENSE`](LICENSE). Upstream components in `third_party/` remain
under their original licenses.
