"""Overlap and volume metrics for binary masks.

All functions take two arrays of the same shape. Any non-zero value counts as
foreground. Conventions for empty masks are listed in the README.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def as_binary(mask: np.ndarray) -> np.ndarray:
    """Return ``mask`` as a boolean array (non-zero = foreground)."""
    return np.asarray(mask) != 0


def check_same_shape(pred: np.ndarray, gt: np.ndarray) -> None:
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: prediction {pred.shape} vs ground truth {gt.shape}")


def check_spacing(spacing: Sequence[float] | None, ndim: int) -> tuple[float, ...]:
    """Validate voxel spacing; ``None`` means 1.0 along every axis."""
    if spacing is None:
        return (1.0,) * ndim
    spacing = tuple(float(s) for s in spacing)
    if len(spacing) != ndim:
        raise ValueError(f"Spacing has {len(spacing)} values but the mask has {ndim} dimensions")
    if any(s <= 0 for s in spacing):
        raise ValueError(f"Spacing must be positive, got {spacing}")
    return spacing


def confusion_counts(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int]:
    """Return (true positives, false positives, false negatives) voxel counts."""
    pred, gt = as_binary(pred), as_binary(gt)
    check_same_shape(pred, gt)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    return tp, fp, fn


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice similarity coefficient, 2|A∩B| / (|A| + |B|). Both empty → 1.0."""
    tp, fp, fn = confusion_counts(pred, gt)
    denom = 2 * tp + fp + fn
    return 1.0 if denom == 0 else 2 * tp / denom


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over union (Jaccard index), |A∩B| / |A∪B|. Both empty → 1.0."""
    tp, fp, fn = confusion_counts(pred, gt)
    denom = tp + fp + fn
    return 1.0 if denom == 0 else tp / denom


def sensitivity(pred: np.ndarray, gt: np.ndarray) -> float:
    """Recall, TP / (TP + FN). Empty ground truth → NaN."""
    tp, _, fn = confusion_counts(pred, gt)
    return float("nan") if tp + fn == 0 else tp / (tp + fn)


def precision(pred: np.ndarray, gt: np.ndarray) -> float:
    """Positive predictive value, TP / (TP + FP). Empty prediction → NaN."""
    tp, fp, _ = confusion_counts(pred, gt)
    return float("nan") if tp + fp == 0 else tp / (tp + fp)


def volume(mask: np.ndarray, spacing: Sequence[float] | None = None) -> float:
    """Foreground volume in physical units (mm³ for 3D masks with spacing in mm)."""
    mask = as_binary(mask)
    spacing = check_spacing(spacing, mask.ndim)
    return float(np.count_nonzero(mask) * np.prod(spacing))
