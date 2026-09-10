"""Candidate-selection signals used in phase 3 (fishseg.postprocess).

  * ``contains_any``       — does a point land on a foreground pixel of a mask?
  * ``bgs_flow_midpoint``  — an independent (tracker-free) fallback point:
       centroid of (bg-subtraction mask AND high RAFT-flow-magnitude pixels)
       between frame f and f +/- FRAME_STRIDE, each frame composited with its
       own bg-sub mask.
"""
import numpy as np

from fishseg.bgsub import get_bgs_masks
from fishseg.config import FRAME_STRIDE
from fishseg.raft_flow import read_frame

FLOW_THRESHOLD = 0.5  # matches refine_mask's default

__all__ = ["contains_any", "bgs_flow_midpoint", "FLOW_THRESHOLD"]


def contains_any(mask, pts):
    h, w = mask.shape
    for x, y in pts:
        x, y = int(x), int(y)
        if 0 <= y < h and 0 <= x < w and mask[y, x]:
            return True
    return False


def bgs_flow_midpoint(raft, video_path, frame_num, background):
    frame_1 = read_frame(video_path, frame_num)
    if frame_1 is None:
        return None

    frame_2 = None
    for cand in (frame_num + FRAME_STRIDE, frame_num - FRAME_STRIDE):
        if cand < 0:
            continue
        frame_2 = read_frame(video_path, cand)
        if frame_2 is not None:
            break
    if frame_2 is None:
        return None

    mask_1 = get_bgs_masks(frame_1, background) > 0
    mask_2 = get_bgs_masks(frame_2, background) > 0
    if mask_1.sum() == 0:
        return None

    norm_1 = mask_1.astype(np.uint8)[:, :, np.newaxis]
    norm_2 = mask_2.astype(np.uint8)[:, :, np.newaxis]
    warped_1 = (frame_1 * norm_1 + (1 - norm_1) * background).astype(np.uint8)
    warped_2 = (frame_2 * norm_2 + (1 - norm_2) * background).astype(np.uint8)

    magnitude = raft.magnitude(warped_1, warped_2)
    refined = mask_1 & (magnitude > FLOW_THRESHOLD)
    if refined.sum() == 0:
        return None

    ys, xs = np.where(refined)
    return (float(xs.mean()), float(ys.mean()))
