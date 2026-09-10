"""Median-background subtraction into a rough foreground silhouette.

Consolidated from the two-file arrangement in the original research tree
(``generate_pseudolabels_utils.py`` held ``get_bgs_masks`` but referenced three
helpers — ``preprocess_frame`` / ``morph_it`` / ``overlay_mask_on_image`` — that
only existed in a sibling copy, so the shipped function raised ``NameError``).
Here they live together and the stray debug ``cv2.imwrite`` calls are removed.

``get_bgs_masks(image_rgb, background_rgb)`` returns a uint8 {0,255} mask: the
current frame is colour-normalised, differenced against the median background,
thresholded, morphologically cleaned, and small specks are dropped.
"""
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models.optical_flow import raft_small
from torchvision.utils import flow_to_image  # noqa: F401  (kept for API parity)


# --------------------------------------------------------------- colour helpers
def _vibrance(img_hsv: np.ndarray, amount: int) -> np.ndarray:
    amount = min(amount, 100)
    sat_increase = ((255 - img_hsv[:, :, 1]) / 255 * amount).astype(np.uint8)
    img_hsv[:, :, 1] = np.clip(img_hsv[:, :, 1] + sat_increase, 0, 255)
    return img_hsv


def _brighten_shadows(img_hsv: np.ndarray, amount: int) -> np.ndarray:
    amount = min(amount, 100)
    val_inc = ((255 - img_hsv[:, :, 2]) / 255 * amount).astype(np.uint8)
    img_hsv[:, :, 2] = np.clip(img_hsv[:, :, 2] + val_inc, 0, 255)
    return img_hsv


def preprocess_frame(img: np.ndarray, adjust_vibrance: bool = True, vibrance_amount: int = 45,
                     adjust_shadows: bool = True, brighten_amount: int = 45) -> np.ndarray:
    """Vibrance + shadow-lift colour normalisation (operates in HSV, returns RGB)."""
    if not (adjust_vibrance or adjust_shadows):
        return img
    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    if adjust_vibrance:
        img_hsv = _vibrance(img_hsv, vibrance_amount)
    if adjust_shadows:
        img_hsv = _brighten_shadows(img_hsv, brighten_amount)
    return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)


def morph_it(mask: np.ndarray) -> np.ndarray:
    """Close small holes, then open to drop isolated-pixel noise."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def overlay_mask_on_image(image: np.ndarray, mask: np.ndarray,
                          color: tuple = (0, 0, 255), alpha: float = 0.5) -> np.ndarray:
    """Blend a binary mask onto an image as a translucent colour overlay."""
    color = np.asarray(color).reshape(1, 1, 3)
    colored_mask = np.stack([mask, mask, mask], axis=2)
    masked_image = np.ma.MaskedArray(image, mask=(colored_mask == 255), fill_value=color)
    image_overlay = masked_image.filled()
    return cv2.addWeighted(image, 1 - alpha, image_overlay.astype(image.dtype), alpha, 0)


# ---------------------------------------------------------- background subtraction
def get_bgs_masks(image: np.ndarray, background: np.ndarray,
                  adjust_vibrance: bool = True, vibrance_amount: int = 45,
                  adjust_shadows: bool = True, brighten_amount: int = 45,
                  threshold: int = 20) -> np.ndarray:
    """Rough foreground silhouette of ``image`` (RGB) vs a median ``background`` (RGB)."""
    image = image.copy()
    height, width, _ = image.shape
    area_threshold = height * width * 0.0001  # drop very small specks

    processed_bg = preprocess_frame(background, adjust_vibrance, vibrance_amount,
                                    adjust_shadows, brighten_amount).astype(np.int16)
    processed_bg = cv2.GaussianBlur(processed_bg, (3, 3), 0)

    processed_image = preprocess_frame(image, adjust_vibrance, vibrance_amount,
                                       adjust_shadows, brighten_amount).astype(np.int16)
    processed_image = cv2.GaussianBlur(processed_image, (3, 3), 0)

    difference = np.abs(np.subtract(processed_bg, processed_image))
    channels_sum_diff = (np.sum(difference, axis=2) / 3).astype(np.uint8)

    _, mask_binary = cv2.threshold(channels_sum_diff, threshold, 255, cv2.THRESH_BINARY)
    mask_binary = mask_binary.astype(np.uint8)
    mask_binary = cv2.morphologyEx(
        mask_binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 5)))

    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cleaned_mask = np.zeros(mask_binary.shape, dtype=np.uint8)
    for contour in contours:
        if cv2.contourArea(contour) > area_threshold:
            cv2.drawContours(cleaned_mask, [contour], -1, 255, cv2.FILLED)

    return morph_it(cleaned_mask)


# --------------------------------------------------------------- RAFT input tensor
def to_tensor(image: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 RGB -> normalised 1x3xHxW float tensor for torchvision RAFT."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=0.5, std=0.5),
    ])
    return transform(Image.fromarray(image)).unsqueeze(0)


__all__ = [
    "get_bgs_masks", "to_tensor", "preprocess_frame", "morph_it",
    "overlay_mask_on_image", "raft_small",
]
