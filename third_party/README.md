# Third-party modifications

The pipeline builds on two external repos. This folder holds **only the files we
changed**, as both a full copy (for reading) and a `.patch` (for applying to a
clean checkout). Nothing here is meant to run standalone.

## `cotracker/` — CoTracker3 (facebookresearch/co-tracker)

| file | change |
|---|---|
| `train_on_real_data.py` | hybrid ground-truth / teacher supervision from the DeepFish Localization point CSV; guard for `T == 1` clips in `compute_flow_magnitudes_gpu`; `--csv_annotations_path` no longer defaults to a non-existent file. `train_on_real_data.patch` is the diff vs CoTracker3 commit `0b6edd2` ("Release CoTracker3"). |

Apply:
```bash
cd /path/to/co-tracker
cp /path/to/this/repo/third_party/cotracker/train_on_real_data.py .
#  or:  git apply /path/to/this/repo/third_party/cotracker/train_on_real_data.patch
```

> CoTracker3 code and weights are CC BY-NC 4.0. Check those terms before any
> commercial use.

## `mevis/` — MeViS / LMPM++ (henghuiding/MeViS)

`mevis_lmpm.patch` is the combined diff of three files:

| file | change |
|---|---|
| `lmpm/data/datasets/builtin.py` | registers `mevis_cotracker_pred`, `…_run1_normal`, `…_run2_trainonly`, `…_hparam_v1` datasets (all share one `JPEGImages/`, differ only in `meta_expressions.json`) |
| `train_net_lmpm.py` | reads point CSVs from `LMPM_COTRACKER_POINTS_CSV` / `LMPM_POINT_LABELS_CSV` env vars and threads them into `inference_on_dataset` |
| `lmpm/evaluation/evaluator.py` | saves the **K=5 ranked candidate masks** per frame (`candidate_0/`…`candidate_4/`) plus `score.txt`, and adds point-containment / largest-area candidate helpers |

The full modified `builtin.py`, `evaluator.py`, `train_net_lmpm.py` are also
copied here for reference.

Apply:
```bash
cd /path/to/MeViS
git apply /path/to/this/repo/third_party/mevis/mevis_lmpm.patch
```

> The MeViS working tree had other unrelated local edits
> (`configs/lmpm_SWIN_bs8.yaml`, `lmpm/data/augmentation.py`,
> `lmpm/data/dataset_mapper.py`, `lmpm/lmpm_model.py`, the transformer decoder,
> `mask_former_head.py`, `tools/eval_mevis.py`). Those are **not** part of this
> pipeline's contribution and are not included; use upstream for them.
