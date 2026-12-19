# Weakly Supervised Fish Segmentation through Point-Supervised Tracking and Motion-Informed Language

**Vedanth Kallakuri, Katherine A. Skinner** · IEEE OCEANS 2026 · [arXiv:2610.29047](https://arxiv.org/abs/2610.29047)

## Problem

Dense labeling of underwater video is expensive and slow, because every fish in every frame needs a pixel-accurate mask. Our goal is to train with only **point labels** (one click per fish) and still produce **dense segmentation masks**.

## Method

![Pipeline](assets/figures/MethodologyOverview.png)

The pipeline has four steps. First, a CoTracker3 point tracker, fine-tuned on sparse point labels, follows each fish's point through the video. Second, an LLM turns each point trajectory into a motion-based language query, such as *"the fish moves diagonally down and to the right"*. Third, that query prompts LMPM++, a motion-aware language segmentation model, which returns candidate masks. Finally, background subtraction and RAFT optical flow refine those masks.

## Results

Results on the DeepFish FishSeg test set (IoU):

| Method | Background | Foreground | mIoU |
|---|---:|---:|---:|
| Affinity-LCFCN | 0.989 | 0.563 | 0.776 |
| SAM2\* | **0.996** | 0.758 | 0.873 |
| LangSAM | 0.993 | 0.780 | 0.887 |
| Saleh et al. | 0.992 | 0.818 | 0.905 |
| **Ours** | 0.993 | **0.843** | **0.918** |

\* SAM2 needs ground-truth point prompts at test time.

![Qualitative results](assets/figures/Qualitative.png)

## Run the code

You need [DeepFish](https://alzayats.github.io/DeepFish/) and the [MeViS](https://github.com/henghuiding/MeViS) repo (for LMPM++). You do **not** need CoTracker or an OpenAI key, because the tracked points and language queries already ship in `assets/`.

```bash
pip install -r requirements.txt && pip install -e .

# 1. Set up MeViS with our patch (third_party/mevis/) and run LMPM++ inference
#    on the shipped queries. See scripts/lmpm_inference.md.
# 2. Refine the masks and evaluate:
python scripts/phase3_postprocess.py
python scripts/eval_miou.py
```

To rerun tracking and query generation from scratch, which needs CoTracker3 and an OpenAI key, see [SETUP.md](SETUP.md) and [docs/PIPELINE.md](docs/PIPELINE.md).
