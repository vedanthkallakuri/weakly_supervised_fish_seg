# Pipeline — end to end

```
 seed click (1 per fish)
        │
        ▼
╔═══ PHASE 1 — point-supervised tracking ═══════════════════════╗
║  fine-tune CoTracker3 on DeepFish Localization clicks         ║
║  → track each seed click through its clip                     ║
║  scripts/phase1_track.py  {train | infer}                     ║
╚══════════════════════╤═══════════════════════════════════════╝
                       │  points CSV  (filename, "x,y;x,y;…" every 10 frames)
                       ▼
╔═══ PHASE 2 — motion-informed language ════════════════════════╗
║  gpt-4o-mini: static position | positional-motion expression  ║
║  scripts/phase2_language.py                                   ║
╚══════════════════════╤═══════════════════════════════════════╝
                       │  meta_expressions.json  (1 expression / video)
                       ▼
        ─── LMPM++ (MeViS) — external, scripts/lmpm_inference.md ───
                       │  K=5 ranked candidate masks per scored frame
                       ▼
╔═══ PHASE 3 — optical-flow / bg-subtraction post-processing ═══╗
║  1  select   3-signal union (point ∪ bg-sub ∪ bg-sub+flow)    ║  FG 0.806
║  2  refine   RAFT flow vs median-background composite          ║  FG 0.818
║  3  shape    drop thin elongated blobs (pole / mooring line)   ║  FG 0.834
║  4  count    keep (#tracked points) largest blobs             ║  FG 0.835
║  5  holes    fill enclosed interior holes                     ║  FG 0.835
║  scripts/phase3_postprocess.py   →  outputs/results/final/    ║
╚═══════════════════════════════════════════════════════════════╝
```

## Full run

Assumes `SETUP.md` is done and the env vars are exported.

```bash
# ── PHASE 1 ────────────────────────────────────────────────────────────────
python scripts/phase1_track.py train \
    $COTRACKER_ROOT/checkpoints/baseline_offline.pth \
    $COTRACKER_ROOT/checkpoints/fish_finetuned
python scripts/phase1_track.py infer \
    $COTRACKER_ROOT/checkpoints/fish_finetuned/model_cotracker_three_000980.pth \
    $FISHSEG_OUTPUTS/points_cotracker_pred_test.csv
#   (matches assets/points_cotracker_pred_test.csv for the paper's checkpoint)

# ── PHASE 2 ────────────────────────────────────────────────────────────────
export OPENAI_API_KEY=...
python scripts/phase2_language.py \
    $FISHSEG_OUTPUTS/points_cotracker_pred_test.csv \
    $FISHSEG_OUTPUTS/meta_expressions.json
#   (matches assets/meta_expressions.json)

# ── LMPM++ inference (external) ────────────────────────────────────────────
# run inside your patched MeViS checkout — see scripts/lmpm_inference.md
export FISHSEG_LMPM_INFERENCE=$MEVIS_ROOT/output/mevis/<run>/inference

# ── PHASE 3 ────────────────────────────────────────────────────────────────
python scripts/phase3_postprocess.py

# ── eval + inspection ─────────────────────────────────────────────────────
python scripts/eval_miou.py
python scripts/diagnostic_overlay.py outputs/results/final outputs/overlays
```

To reproduce **only phase 3** (the paper's contribution downstream of
off-the-shelf tracking / LLM / LMPM), skip phases 1–2 and use the shipped
`assets/points_cotracker_pred_test.csv` + `assets/meta_expressions.json`.

## Tuning an individual phase-3 step

```python
from fishseg import postprocess

postprocess.select_candidates(lmpm_root, points_csv, "out/1_selected")
postprocess.refine_masks("out/1_selected", points_csv, "out/2_refined", threshold=0.15)
postprocess.filter_shape("out/2_refined", "out/3_shape", ar_threshold=6.0, width_threshold=130)
postprocess.filter_blob_count("out/3_shape", points_csv, "out/4_count")
postprocess.fill_holes("out/4_count", "out/final")
```
