# Pipeline — end to end

```
 seed click (1 per fish)
        │
        ▼
┌─────────────────────────┐
│ 1. CoTracker3 (offline) │  fine-tuned on DeepFish Localization clicks
│    point tracking       │  01_train_cotracker.py / 02_extract_points.py
└───────────┬─────────────┘  03_export_points_csv.py
            │  points CSV  (filename, "x,y;x,y;…" every 10 frames)
            ▼
┌─────────────────────────┐
│ 2. LLM referring        │  gpt-4o-mini: static position | positional motion
│    expression           │  04_generate_expressions.py  →  meta_expressions.json
└───────────┬─────────────┘
            │  1 short expression per video
            ▼
┌─────────────────────────┐
│ 3. LMPM++ (MeViS)       │  language-conditioned; saves K=5 candidate tubes
│    candidate masks      │  third_party/mevis + LMPM_COTRACKER_POINTS_CSV
└───────────┬─────────────┘  <inference>/<video>/0/candidate_{0..4}/<frame>.png
            │
            ▼
┌─────────────────────────┐
│ 4. 3-signal selection   │  point ∪ bg-sub-overlap ∪ bg-sub/flow-midpoint
│    05_select_candidates │  fallback: largest-area candidate      FG 0.806
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│ 5. RAFT refinement      │  bg-composited frame pair → flow → prune still pixels
│    06_refine_masks      │  threshold 0.12, bg = first 150 frames FG 0.818
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│ 6a shape filter         │  drop thin elongated blobs (pole / mooring line)
│    07_filter_shape      │  aspect ≥ 6 and width ≤ 130 px         FG 0.834
├─────────────────────────┤
│ 6b blob-count filter    │  keep (#tracked points) largest blobs  FG 0.835
│    08_filter_blob_count │
├─────────────────────────┤
│ 6c hole fill            │  fill enclosed interior holes          FG 0.835
│    09_fill_holes        │                                  → outputs/results/final/
└─────────────────────────┘
```

## Full run

Assumes `SETUP.md` is done and env vars are exported.

```bash
# ---- stage 1: tracking -------------------------------------------------------
python scripts/01_train_cotracker.py \
    $COTRACKER_ROOT/checkpoints/baseline_offline.pth \
    $COTRACKER_ROOT/checkpoints/fish_finetuned
python scripts/02_extract_points.py \
    $COTRACKER_ROOT/checkpoints/fish_finetuned/model_cotracker_three_000980.pth
python scripts/03_export_points_csv.py
#   -> $FISHSEG_OUTPUTS/points_cotracker_pred_test.csv
#   (matches assets/points_cotracker_pred_test.csv for the paper's checkpoint)

# ---- stage 2: language ------------------------------------------------------
export OPENAI_API_KEY=...
python scripts/04_generate_expressions.py \
    $FISHSEG_OUTPUTS/points_cotracker_pred_test.csv \
    $FISHSEG_OUTPUTS/meta_expressions.json
#   (matches assets/meta_expressions.json)

# ---- stage 3: LMPM++ inference --------------------------------------------
# run inside your patched MeViS checkout — see scripts/stage3_lmpm.md
export FISHSEG_LMPM_INFERENCE=$MEVIS_ROOT/output/mevis/<run>/inference

# ---- stages 4-6: selection -> final masks ---------------------------------
python scripts/05_select_candidates.py
python scripts/06_refine_masks.py
python scripts/07_filter_shape.py
python scripts/08_filter_blob_count.py
python scripts/09_fill_holes.py

# ---- eval + inspection ---------------------------------------------------
python scripts/eval_miou.py
python scripts/diagnostic_overlay.py outputs/results/final outputs/overlays
```

To reproduce **only stages 4–6** (the paper's contribution downstream of
off-the-shelf tracking/LLM/LMPM), skip stages 1–2 and use the shipped
`assets/*.csv` / `assets/*.json` — they are the exact stage-1/2 outputs.
