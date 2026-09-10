"""RAFT optical-flow + median-background compositing primitives.

Shared by the candidate-selection (stage 4) and mask-refinement (stage 5)
scripts. Lifted from the original ``refine_lmpm_masks_raft.py`` with the
hardcoded path constants removed (they now live in :mod:`fishseg.config`).
"""
import csv

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_small

from fishseg.bgsub import to_tensor
from fishseg.config import FRAME_STRIDE  # noqa: F401  (re-exported for callers)

__all__ = [
    "RaftFlow", "load_points_csv", "mean_displacement", "translate_mask",
    "compute_median_background", "compute_median_background_first_n",
    "read_frame", "read_mask", "refine_mask", "FRAME_STRIDE",
]


def load_points_csv(path):
    """CSV with columns ``filename,points`` -> {(video_stem, frame_num): [(x, y), ...]}."""
    points = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            stem, frame_part = row["filename"].rsplit("_f", 1)
            frame_num = int(frame_part.split(".")[0])
            pts = []
            if row["points"].strip():
                for p in row["points"].split(";"):
                    x, y = p.split(",")
                    pts.append((float(x), float(y)))
            points[(stem, frame_num)] = pts
    return points


def mean_displacement(points_dict, video, frame_a, frame_b):
    """Mean (dx, dy) of the tracked points between two frames, or ``None``."""
    pa = points_dict.get((video, frame_a))
    pb = points_dict.get((video, frame_b))
    if not pa or not pb:
        return None
    n = min(len(pa), len(pb))
    dxs = [pb[i][0] - pa[i][0] for i in range(n)]
    dys = [pb[i][1] - pa[i][1] for i in range(n)]
    return float(np.mean(dxs)), float(np.mean(dys))


def translate_mask(mask, dx, dy):
    """Rigid-shift a mask by (dx, dy) with nearest-neighbour sampling."""
    h, w = mask.shape
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    return cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)


def compute_median_background(video_path, num_frames=50, skip=1):
    """Per-pixel median over ``num_frames`` frames sampled every ``skip`` frames."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = list(range(0, total_frames, skip))[:num_frames]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        return None
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def compute_median_background_first_n(video_path, num_frames=150):
    """Per-pixel median over the first ``num_frames`` *contiguous* frames.

    Contiguous-from-0 sampling beat spreading frames across the whole clip in
    every configuration tested (see docs/REPRODUCTION.md) — likely cv2 seek
    inaccuracy on large frame-index jumps in compressed video.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in range(0, min(total_frames, num_frames)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        return None
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def read_frame(video_path, frame_num):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def read_mask(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


class RaftFlow:
    """Thin wrapper around torchvision's ``raft_small`` returning flow magnitude."""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = raft_small(pretrained=True, progress=False).to(self.device).eval()

    @torch.no_grad()
    def magnitude(self, image_1, image_2):
        t1 = to_tensor(image_1).to(self.device)
        t2 = to_tensor(image_2).to(self.device)
        flow = self.model(t1, t2)[-1]
        flow_np = flow[0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32)
        return np.sqrt(flow_np[..., 0] ** 2 + flow_np[..., 1] ** 2)


def refine_mask(raft, frame_1, frame_2, mask_1, mask_2, background, threshold=0.5):
    """Keep only ``mask_1`` pixels whose composited-frame RAFT flow exceeds ``threshold``."""
    norm_1 = ((mask_1 > 0).astype(np.uint8))[:, :, np.newaxis]
    norm_2 = ((mask_2 > 0).astype(np.uint8))[:, :, np.newaxis]
    warped_1 = (frame_1 * norm_1 + (1 - norm_1) * background).astype(np.uint8)
    warped_2 = (frame_2 * norm_2 + (1 - norm_2) * background).astype(np.uint8)
    magnitude = raft.magnitude(warped_1, warped_2)
    return ((mask_1 > 0) & (magnitude > threshold)).astype(np.uint8) * 255
