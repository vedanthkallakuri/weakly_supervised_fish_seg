"""Weakly-supervised fish segmentation pipeline — shared library code.

Import surface used by the stage scripts in ``scripts/``:

    from fishseg import config
    from fishseg.raft_flow import RaftFlow, compute_median_background, ...
    from fishseg.selection_signals import bgs_flow_midpoint, contains_any
    from fishseg.bgsub import get_bgs_masks, to_tensor
"""
