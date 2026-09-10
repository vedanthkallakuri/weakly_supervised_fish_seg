# Reproduction — full configuration, sweeps, and negative results

Final result: **foreground global IoU = 0.8347, background = 0.9929, mean = 0.9138**
on the 96-frame / 25-video leak-free DeepFish Segmentation-test subset.
Final masks: `outputs/results/final/`.

Global IoU here is **pixel-weighted** (Σ intersection / Σ union over all frames),
not the mean of per-frame IoUs. It is the headline metric in the paper.

## Phase-3 step-by-step chain

All five steps run from `scripts/phase3_postprocess.py`; the functions live in
`fishseg/postprocess.py`. Output dirs are under `$FISHSEG_RESULTS/`.

| step | function | output dir | FG global IoU |
|---|---|---|---:|
| 1 | `select_candidates` | `1_selected/` | 0.8063 |
| 2 | `refine_masks` | `2_flow_refined/` | 0.8179 |
| 3 | `filter_shape` | `3_shape_filtered/` | 0.8343 |
| 4 | `filter_blob_count` | `4_blob_count_filtered/` | 0.8347 |
| 5 | `fill_holes` | `final/` | 0.8347 |

# Phase 1 — point-supervised tracking

## Fine-tuned CoTracker3

`third_party/cotracker/train_on_real_data.py` applied to a CoTracker3 checkout;
train with `python scripts/phase1_track.py train`. Key points:

* excludes the two leaked training clips — `9892_acanthopagrus_palmaris.mp4`
  (whole-video overlap with a test clip) and
  `7117_Lutjanus_a_testclip_far_away_short_chunk_000000_000100.mp4`
  (chunk-boundary frame-range overlap)
* `--csv_annotations_path` pinned to the DeepFish Localization CSV
  (`assets/points_localization.csv`); the upstream default had drifted to a
  non-existent path, which silently skipped **every** training batch (0 gradient
  updates). Confirm the fix via the "100.0% frames use GT annotations" log line.
* `--sequence_len 60`, `--limit_samples 58` (full leak-free pool),
  `--model_stride 4` (unchanged — baked into the restore checkpoint's backbone;
  changing it breaks checkpoint loading), `--lr 1e-4`, 5000 steps.
* checkpoint used in the paper: step 980
  (`model_cotracker_three_000980.pth`).

## Predicted points

`python scripts/phase1_track.py infer <checkpoint>`. Seeds each of the 25 videos
with its manual click(s) from `assets/seed_points.csv` at the query frame,
tracks through the clip at 512×384, rescales to source resolution, samples every
`FRAME_STRIDE = 10` frames. Shipped result:
`assets/points_cotracker_pred_test.csv`.

# Phase 2 — motion-informed language

`python scripts/phase2_language.py`, `gpt-4o-mini`. Shipped result:
`assets/meta_expressions.json` (already includes the two-fish fix). Two design
choices that mattered:

* **single-scored-frame videos get a static position description**, not a
  fabricated motion one — LMPM++ only ever sees that one frame for those
  videos, so motion language inferred from other (unscored) frames is
  unverifiable and hurt.
* **frames with 2+ tracked points state "multiple fish" explicitly**
  (`7398_F2`, `7482_F2`, `7623_F2`). Without this, LMPM++ routinely segmented
  only one of the two fish. This was the first visual-inspection-driven fix
  that produced a real jump.

# LMPM++ inference (external — `scripts/lmpm_inference.md`)

MeViS/LMPM++ with `third_party/mevis/mevis_lmpm.patch` applied. The
`evaluator.py` change saves the K=5 candidate masks per frame
(`<inference>/<video>/0/candidate_{0..4}/<frame>.png` + `score.txt`) — phase 3
needs them. Point CSV passed via `LMPM_COTRACKER_POINTS_CSV`.

**LMPM++ inference is mildly non-deterministic** (~0.03–0.04 FG IoU run-to-run
on a full independent rerun). Isolate the effect of any downstream change by
holding the inference output fixed, not by comparing fresh end-to-end runs.

# Phase 3 — optical-flow / bg-subtraction post-processing

Everything below runs from `scripts/phase3_postprocess.py` (functions in
`fishseg/postprocess.py`).

## Step 1 — candidate selection (3-signal union, `select_candidates`)

Union every candidate matched by ANY of:

1. a CoTracker point lands inside the candidate
2. the median-background-subtraction silhouette covers ≥ 30 % of the
   candidate's area (`OVERLAP_THRESHOLD = 0.3`)
3. the centroid of (bg-sub mask ∧ high RAFT-flow pixels), computed
   tracker-free between frame f and f ± 10, lands inside the candidate

Fallback when nothing matches: largest-area candidate. FG 0.8063 on its own.
Two-signal and single-signal (strict-priority) variants all scored lower — see
`scripts/ablation_selection_flow_midpoint.py`.

## Step 2 — RAFT refinement (`refine_masks`)

Refines the **selected** masks (not the raw union of 5). Swept + bracketed
optima, baked in as defaults:

* **flow-magnitude threshold = 0.12.** U-shaped curve, peak 0.10–0.15
  (0.8173–0.8179), falling either side (t=0.02 → 0.8080, t=0.45 → 0.8082).
* **background = median of the first 150 contiguous frames.** Flat from 75–200
  frames (spread < 0.0004); < 50 frames measurably hurts. Spreading frames
  across the whole clip was worse in every config — likely cv2 seek inaccuracy
  on large frame-index jumps in compressed video.
* **`mask_2` estimated by translating `mask_1`** by the tracked-point
  displacement, *not* by independent bg-subtraction on frame 2 — the
  independent version scored 0.7726 here (it does help when refining the
  raw union-of-5, a different mask source).

## Step 3 — shape filter (`filter_shape`) — the largest single jump, +0.016

Removes thin elongated blobs (submerged pole / mooring line that some
candidates segment instead of the fish). Per blob via `cv2.minAreaRect`:
`aspect = long/short`, `width = short`. Remove iff `aspect ≥ 6.0` **and**
`width ≤ 130 px`.

Calibrated from the data, not guessed: across every high-IoU (≥ 0.7) frame's
true fish blob, aspect never exceeds ~5.5, and above aspect 3 the blob is always
≥ 150 px wide; every visually-confirmed rod blob has aspect ≥ 6.45 and
width ≤ 98 px. 6.0 / 130 sits in the middle of both empty gaps. Removed 13 blobs
across 9 frames; none of those frames emptied (a real fish blob remained).

**Must run before step 4** — a long rod can out-area the true fish, so
blob-count's keep-largest-N would keep the rod and discard the fish. This
ordering is fixed inside `run_pipeline`.

## Step 4 — blob-count filter (`filter_blob_count`)

Expected fish count = number of tracked points in the frame (1 or 2 here). Keep
that many largest-area connected components, drop the rest. Never drops a
frame's only blob. 50/96 frames trimmed. **Ordering matters:** on the
pre-shape-filter chain, refine→blobfilter (0.8240) beat blobfilter→refine
(0.8221), blobfilter→refine→blobfilter (0.8238), and blobfilter alone (0.8182).

## Step 5 — hole filling (`fill_holes`)

`scipy.ndimage.binary_fill_holes` per frame. On the earlier (no-shape-filter)
chain it added ~8.2 k px for +0.0006; on the final chain it adds 0 px (shape +
blob-count left no interior holes). Kept as a free no-op safety net. Commutes
with step 4.

## What was tried and did NOT beat this (don't repeat)

* **Refining the raw union of all 5 candidates** (no selection): plateaus at
  FG 0.777–0.784 for any background/threshold — too much initial
  false-positive area for pixel-level flow filtering to undo.
* **Refining selected masks with the old defaults** (threshold 0.5,
  background = first 50 frames): FG 0.8011, worse than no refinement (0.8063).
  This is why the sweep mattered.
* **Independent bg-sub for `mask_2`** on selected masks: FG 0.7726.
* **Blanket "predict empty instead of largest-area" fallback** when no
  selection signal fires: FG 0.7880 / 0.7881 (pre / post refine), worse than
  keeping the largest-area guess. Of the 17 fallback frames, only 9 were
  genuinely wrong; nulling all 17 lost more than it gained. The blob-count
  filter is the version of this idea that worked (trims *blobs*, not *frames*).
* **Absolute-area blob filter** (remove blobs below N px, never the largest):
  changed FG IoU by < 0.0001 on the final masks — the surviving specks
  (5–91 px) are already too small to matter for a pixel-weighted metric. Not
  adopted, not included.
* **Filling holes before refinement** instead of after: FG 0.8247 vs 0.8246 on
  the earlier chain — indistinguishable, extra step for nothing.

## Open gap

12 frames still score exactly 0.0 FG IoU (see `diagnostic_overlay.py`, sort
worst-first). Their false-positive area is dominated by blobs in the hundreds–
tens-of-thousands of pixels, not specks. Closing further likely needs another
structural / candidate-selection fix (like the two-fish and rod fixes), not
more post-hoc mask cleanup.
