# Checkpoints

## Fine-tuned CoTracker3 (the paper's model)

The tracker checkpoint used for all reported numbers:

| | |
|---|---|
| file | `model_cotracker_three_000980.pth` |
| size | ~305 MB |
| step | 980 |
| SHA-256 | `ddde01bccfd919ede1899f39b414f5763748c86ec9212f14179a7a7de3e1ee0a` |
| base | CoTracker3 offline `baseline_offline.pth` |
| training config | see `training_config.json` in this folder |

**Download:** _[TODO: attach the .pth to a GitHub Release of this repo, or upload
to Hugging Face, and put the link here]_

```bash
# example once hosted:
curl -L -o checkpoints/model_cotracker_three_000980.pth \
  https://github.com/<user>/weakly-supervised-fish-segmentation/releases/download/v1.0/model_cotracker_three_000980.pth

sha256sum checkpoints/model_cotracker_three_000980.pth   # verify against the hash above
```

Then point stage 1b/2 at it:

```bash
python scripts/02_extract_points.py checkpoints/model_cotracker_three_000980.pth
```

## Training it yourself

`scripts/01_train_cotracker.py` reproduces it from `baseline_offline.pth` and
the DeepFish Localization clicks (`assets/points_localization.csv`). ~5000 steps.
See `docs/REPRODUCTION.md` §1 for the exact configuration and the two data-leak
exclusions.

## Base weights

`baseline_offline.pth` (CoTracker3) and the LMPM++ Swin-Tiny weights are
downloaded from their respective upstream repos — see `SETUP.md`.
