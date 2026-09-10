# Copyright (c) Facebook, Inc. and its affiliates.
import datetime
import logging
import time
from collections import OrderedDict, abc
from contextlib import ExitStack, contextmanager
from typing import List, Union
import torch
from torch import nn

from detectron2.utils.comm import get_world_size, is_main_process
from detectron2.utils.logger import log_every_n_seconds
import os
import numpy as np
from PIL import Image
import pandas as pd


class DatasetEvaluator:
    """
    Base class for a dataset evaluator.

    The function :func:`inference_on_dataset` runs the model over
    all samples in the dataset, and have a DatasetEvaluator to process the inputs/outputs.

    This class will accumulate information of the inputs/outputs (by :meth:`process`),
    and produce evaluation results in the end (by :meth:`evaluate`).
    """

    def reset(self):
        """
        Preparation for a new round of evaluation.
        Should be called before starting a round of evaluation.
        """
        pass

    def process(self, inputs, outputs):
        """
        Process the pair of inputs and outputs.
        If they contain batches, the pairs can be consumed one-by-one using `zip`:

        .. code-block:: python

            for input_, output in zip(inputs, outputs):
                # do evaluation on single input/output pair
                ...

        Args:
            inputs (list): the inputs that's used to call the model.
            outputs (list): the return value of `model(inputs)`
        """
        pass

    def evaluate(self):
        """
        Evaluate/summarize the performance, after processing all input/output pairs.

        Returns:
            dict:
                A new evaluator class can return a dict of arbitrary format
                as long as the user can process the results.
                In our train_net.py, we expect the following format:

                * key: the name of the task (e.g., bbox)
                * value: a dict of {metric name: score}, e.g.: {"AP50": 80}
        """
        pass


class DatasetEvaluators(DatasetEvaluator):
    """
    Wrapper class to combine multiple :class:`DatasetEvaluator` instances.

    This class dispatches every evaluation call to
    all of its :class:`DatasetEvaluator`.
    """

    def __init__(self, evaluators):
        """
        Args:
            evaluators (list): the evaluators to combine.
        """
        super().__init__()
        self._evaluators = evaluators

    def reset(self):
        for evaluator in self._evaluators:
            evaluator.reset()

    def process(self, inputs, outputs):
        for evaluator in self._evaluators:
            evaluator.process(inputs, outputs)

    def evaluate(self):
        results = OrderedDict()
        for evaluator in self._evaluators:
            result = evaluator.evaluate()
            if is_main_process() and result is not None:
                for k, v in result.items():
                    assert (
                        k not in results
                    ), "Different evaluators produce results with the same key {}".format(k)
                    results[k] = v
        return results


def load_point_labels(csv_path):
    """
    Returns a dict: { filename (e.g. '7117_..._f000000.png') -> list of (x, y) tuples }
    """
    df = pd.read_csv(csv_path, dtype=str)
    point_map = {}
    for _, row in df.iterrows():
        fname = row['filename'].strip()
        pts = []
        if pd.notna(row['points']) and row['points'].strip():
            for pair in row['points'].strip().split(';'):
                x, y = pair.strip().split(',')
                pts.append((int(x), int(y)))
        point_map[fname] = pts
    return point_map


def mask_contains_any_point(mask, points):
    """
    mask: 2D numpy bool/float array (H, W)
    points: list of (x, y) tuples  — note: x=col, y=row
    Returns True if any point lands on a foreground pixel.
    """
    h, w = mask.shape
    for (x, y) in points:
        if 0 <= y < h and 0 <= x < w:
            if mask[y, x]:  # foreground
                return True
    return False


# Below this fraction of the frame's pixels, a mask is treated as "little to no
# foreground" (matches the speck-filtering convention in generate_pseudolabels_utils).
MIN_FG_AREA_FRACTION = 0.0001


def pick_largest_area_candidate(topk_masks, j):
    """
    Among the K candidate masks for frame j, returns the one with the largest
    foreground area. Many low-ranked candidates are small/partial fragments
    (fins, spurious regions), so picking by median area skews toward those
    fragments rather than a complete fish; the largest candidate is the more
    robust proxy for "a full fish blob" when no point can disambiguate.
    """
    masks = [topk_masks[k, j].cpu().numpy() for k in range(topk_masks.shape[0])]
    areas = [float(m.sum()) for m in masks]
    best_idx = int(np.argmax(areas))
    return masks[best_idx]


def inference_on_dataset(
    model, data_loader, evaluator: Union[DatasetEvaluator, List[DatasetEvaluator], None], save_dir,
    point_labels_csv=None, cotracker_points_csv=None
):
    """
    Run model on the data_loader and evaluate the metrics with evaluator.
    Also benchmark the inference speed of `model.__call__` accurately.
    The model will be used in eval mode.

    Args:
        model (callable): a callable which takes an object from
            `data_loader` and returns some outputs.

            If it's an nn.Module, it will be temporarily set to `eval` mode.
            If you wish to evaluate a model in `training` mode instead, you can
            wrap the given model and override its behavior of `.eval()` and `.train()`.
        data_loader: an iterable object with a length.
            The elements it generates will be the inputs to the model.
        evaluator: the evaluator(s) to run. Use `None` if you only want to benchmark,
            but don't want to do any evaluation.

    Returns:
        The return value of `evaluator.evaluate()`
    """
    num_devices = get_world_size()
    logger = logging.getLogger(__name__)
    logger.info("Start inference on {} batches".format(len(data_loader)))

    point_map = load_point_labels(point_labels_csv) if point_labels_csv else {}
    cotracker_point_map = load_point_labels(cotracker_points_csv) if cotracker_points_csv else {}

    total = len(data_loader)  # inference data loader must have a fixed length
    # if evaluator is None:
    #     # create a no-op evaluator
    #     evaluator = DatasetEvaluators([])
    # if isinstance(evaluator, abc.MutableSequence):
    #     evaluator = DatasetEvaluators(evaluator)
    # evaluator.reset()

    num_warmup = min(5, total - 1)
    start_time = time.perf_counter()
    total_data_time = 0
    total_compute_time = 0
    total_eval_time = 0
    with ExitStack() as stack:
        if isinstance(model, nn.Module):
            stack.enter_context(inference_context(model))
        stack.enter_context(torch.no_grad())

        start_data_time = time.perf_counter()
        for idx, inputs in enumerate(data_loader):
            total_data_time += time.perf_counter() - start_data_time
            if idx == num_warmup:
                start_time = time.perf_counter()
                total_data_time = 0
                total_compute_time = 0
                total_eval_time = 0

            start_compute_time = time.perf_counter()
            outputs = model(inputs)
            video_len = inputs[0]["length"]
            all_pred_masks = outputs['pred_masks'][0]
            save_path = os.path.join(save_dir, inputs[0]["video_name"], inputs[0]["exp_id"])
            frames = inputs[0]['file_names']
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            for j in range(video_len):
                frame_name = frames[j]
                mask = all_pred_masks[j].cpu().numpy().astype(np.float32)
                mask = Image.fromarray(mask * 255).convert('L')
                file_name = frame_name.split('/')[-1][:-4]
                save_file = os.path.join(save_path, file_name + ".png")
                mask.save(save_file)
            
            if 'all_pred_masks' in outputs:
                topk_masks = outputs['all_pred_masks']
                topk_scores = outputs['all_pred_scores']
                
                for k in range(topk_masks.shape[0]):
                    candidate_save_path = os.path.join(
                        save_dir, inputs[0]["video_name"], inputs[0]["exp_id"], f"candidate_{k}"
                    )
                    os.makedirs(candidate_save_path, exist_ok=True)

                    with open(os.path.join(candidate_save_path, "score.txt"), "w") as f:
                        f.write(str(topk_scores[k]))

                    for j in range(video_len):
                        frame_name = frames[j]
                        mask = topk_masks[k, j].cpu().numpy().astype(np.float32)
                        mask = Image.fromarray(mask * 255).convert('L')
                        file_name = frame_name.split('/')[-1][:-4]
                        mask.save(os.path.join(candidate_save_path, file_name + ".png"))
            
                if point_map:
                    point_combined_path = os.path.join(save_path, "point_combined")
                    os.makedirs(point_combined_path, exist_ok=True)

                    for j in range(video_len):
                        frame_name = frames[j]
                        file_name = frame_name.split('/')[-1][:-4]
                        png_name = file_name + ".png"

                        # Look up points for this frame
                        points = point_map.get(png_name, [])

                        # Find which candidate masks contain at least one point
                        selected_masks = []
                        for k in range(topk_masks.shape[0]):
                            mask_np = topk_masks[k, j].cpu().numpy()  # (H, W) bool
                            if len(points) == 0 or mask_contains_any_point(mask_np, points):
                                selected_masks.append(mask_np)

                        if selected_masks:
                            # Union of all selected candidate masks
                            combined = np.zeros_like(selected_masks[0], dtype=bool)
                            for m in selected_masks:
                                combined = np.logical_or(combined, m)
                        else:
                            # No candidate contained a point — fall back to best mask
                            combined = all_pred_masks[j].cpu().numpy().astype(bool)

                        combined_img = Image.fromarray(
                            combined.astype(np.float32) * 255
                        ).convert('L')
                        combined_img.save(os.path.join(point_combined_path, png_name))

                if cotracker_point_map:
                    cotracker_combined_path = os.path.join(save_path, "point_combined_cotracker")
                    cotracker_best_path = os.path.join(save_path, "point_best_cotracker")
                    cotracker_union2_path = os.path.join(save_path, "point_union2_cotracker")
                    os.makedirs(cotracker_combined_path, exist_ok=True)
                    os.makedirs(cotracker_best_path, exist_ok=True)
                    os.makedirs(cotracker_union2_path, exist_ok=True)

                    for j in range(video_len):
                        frame_name = frames[j]
                        file_name = frame_name.split('/')[-1][:-4]
                        png_name = file_name + ".png"

                        # Look up CoTracker-predicted points for this frame (no GT involved)
                        points = cotracker_point_map.get(png_name, [])

                        # Find which candidate masks contain at least one predicted point,
                        # in descending score order (k=0 is the highest-scoring candidate).
                        matched_ks = []
                        if points:
                            for k in range(topk_masks.shape[0]):
                                mask_np = topk_masks[k, j].cpu().numpy()  # (H, W) bool
                                if mask_contains_any_point(mask_np, points):
                                    matched_ks.append(k)

                        min_fg_pixels = topk_masks.shape[-2] * topk_masks.shape[-1] * MIN_FG_AREA_FRACTION

                        def masks_for(ks):
                            return [topk_masks[k, j].cpu().numpy() for k in ks]

                        def union_of(masks):
                            if not masks:
                                return None
                            combined = np.zeros_like(masks[0], dtype=bool)
                            for m in masks:
                                combined = np.logical_or(combined, m)
                            return combined

                        # Variant 1 (existing): union of ALL matching candidates.
                        combined = union_of(masks_for(matched_ks))
                        if combined is None or combined.sum() < min_fg_pixels:
                            combined = pick_largest_area_candidate(topk_masks, j)
                        Image.fromarray(combined.astype(np.float32) * 255).convert('L').save(
                            os.path.join(cotracker_combined_path, png_name)
                        )

                        # Variant 2: single best-scoring matching candidate (no union), to
                        # avoid over-merging overlapping/fragment candidates that both
                        # happen to contain the tracked point.
                        best = masks_for(matched_ks[:1])
                        best_combined = union_of(best)
                        if best_combined is None or best_combined.sum() < min_fg_pixels:
                            best_combined = pick_largest_area_candidate(topk_masks, j)
                        Image.fromarray(best_combined.astype(np.float32) * 255).convert('L').save(
                            os.path.join(cotracker_best_path, png_name)
                        )

                        # Variant 3: union of at most the top-2 highest-scoring matches
                        # (a middle ground between the full union and the single best).
                        union2 = masks_for(matched_ks[:2])
                        union2_combined = union_of(union2)
                        if union2_combined is None or union2_combined.sum() < min_fg_pixels:
                            union2_combined = pick_largest_area_candidate(topk_masks, j)
                        Image.fromarray(union2_combined.astype(np.float32) * 255).convert('L').save(
                            os.path.join(cotracker_union2_path, png_name)
                        )

            total_compute_time += time.perf_counter() - start_compute_time

            start_eval_time = time.perf_counter()
            # evaluator.process(inputs, outputs)
            total_eval_time += time.perf_counter() - start_eval_time

            iters_after_start = idx + 1 - num_warmup * int(idx >= num_warmup)
            data_seconds_per_iter = total_data_time / iters_after_start
            compute_seconds_per_iter = total_compute_time / iters_after_start
            eval_seconds_per_iter = total_eval_time / iters_after_start
            total_seconds_per_iter = (time.perf_counter() - start_time) / iters_after_start
            if idx >= num_warmup * 2 or compute_seconds_per_iter > 5:
                eta = datetime.timedelta(seconds=int(total_seconds_per_iter * (total - idx - 1)))
                log_every_n_seconds(
                    logging.INFO,
                    (
                        f"Inference done {idx + 1}/{total}. "
                        f"Dataloading: {data_seconds_per_iter:.4f} s/iter. "
                        f"Inference: {compute_seconds_per_iter:.4f} s/iter. "
                        f"Eval: {eval_seconds_per_iter:.4f} s/iter. "
                        f"Total: {total_seconds_per_iter:.4f} s/iter. "
                        f"ETA={eta}"
                    ),
                    n=5,
                )
            start_data_time = time.perf_counter()

    # Measure the time only for this worker (before the synchronization barrier)
    total_time = time.perf_counter() - start_time
    total_time_str = str(datetime.timedelta(seconds=total_time))
    # NOTE this format is parsed by grep
    logger.info(
        "Total inference time: {} ({:.6f} s / iter per device, on {} devices)".format(
            total_time_str, total_time / (total - num_warmup), num_devices
        )
    )
    total_compute_time_str = str(datetime.timedelta(seconds=int(total_compute_time)))
    logger.info(
        "Total inference pure compute time: {} ({:.6f} s / iter per device, on {} devices)".format(
            total_compute_time_str, total_compute_time / (total - num_warmup), num_devices
        )
    )
    # results = evaluator.evaluate()
    # An evaluator may return None when not in main process.
    # Replace it by an empty dict instead to make it easier for downstream code to handle

    results = {}
    return results


@contextmanager
def inference_context(model):
    """
    A context where the model is temporarily changed to eval mode,
    and restored to previous mode afterwards.

    Args:
        model: a torch Module
    """
    training_mode = model.training
    model.eval()
    yield
    model.train(training_mode)
