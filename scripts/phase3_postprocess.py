"""Phase 3 — optical-flow / background-subtraction post-processing.

Turns LMPM++'s K=5 candidate masks into the final segmentation by, in order:

    1. selecting candidates via a 3-signal union
       (tracked point / bg-sub overlap / bg-sub + optical-flow midpoint)
    2. RAFT optical-flow refinement against a median-background composite
       (prunes non-moving false positives)
    3. shape filter   — drop thin elongated blobs (submerged pole / mooring line)
    4. blob-count filter — keep (#tracked points) largest connected components
    5. hole fill      — fill enclosed interior holes

Steps 3-5 are the structural clean-ups; they live in this phase because they
operate on the same motion-refined masks. All thresholds default to the paper's
values (see docs/REPRODUCTION.md). The individual step functions are in
``fishseg.postprocess`` if you want to run or tune one in isolation.

Usage:
    python scripts/phase3_postprocess.py [lmpm_inference_root] [points_csv] [results_root]

Defaults (fishseg/config.py):
    lmpm_inference_root = $FISHSEG_LMPM_INFERENCE
    points_csv          = assets/points_cotracker_pred_test.csv
    results_root        = $FISHSEG_RESULTS   (writes 1_selected/ .. final/)
"""
import os
import sys

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.isdir(os.path.join(_d, "fishseg")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)

from fishseg import postprocess  # noqa: E402

if __name__ == "__main__":
    postprocess.run_pipeline(
        lmpm_inference_root=sys.argv[1] if len(sys.argv) > 1 else None,
        points_csv=sys.argv[2] if len(sys.argv) > 2 else None,
        results_root=sys.argv[3] if len(sys.argv) > 3 else None,
    )
