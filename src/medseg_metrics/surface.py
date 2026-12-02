"""Surface distance metrics: Hausdorff distance, HD95 and ASSD.

Surfaces are the foreground voxels that touch the background along a face
(6-connectivity in 3D, 4-connectivity in 2D). Distances are measured between
voxel centres in physical units, using an exact Euclidean distance transform
that takes the voxel spacing into account.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage

from .metrics import as_binary, check_same_shape, check_spacing


def surface_mask(mask: np.ndarray) -> np.ndarray:
    """Boolean mask of boundary voxels. Voxels on the image border count as boundary."""
    mask = as_binary(mask)
    if not mask.any():
        return np.zeros_like(mask)
    structure = ndimage.generate_binary_structure(mask.ndim, 1)
    eroded = ndimage.binary_erosion(mask, structure=structure, border_value=0)
    return mask & ~eroded


def _union_bbox(pred: np.ndarray, gt: np.ndarray) -> tuple[slice, ...]:
    """Bounding box of both masks plus a one-voxel margin, clipped to the image."""
    coords = np.argwhere(pred | gt)
    lo = np.maximum(coords.min(axis=0) - 1, 0)
    hi = np.minimum(coords.max(axis=0) + 2, pred.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))


def surface_distances(
    pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Directed surface distances.

    Returns two 1-D arrays: the distance from every surface voxel of ``pred`` to
    the nearest surface voxel of ``gt``, and the reverse. Both arrays are empty
    when either mask is empty.
    """
    pred, gt = as_binary(pred), as_binary(gt)
    check_same_shape(pred, gt)
    spacing = check_spacing(spacing, pred.ndim)
    if not pred.any() or not gt.any():
        return np.empty(0), np.empty(0)

    # Cropping to the union bounding box gives identical distances, much faster.
    box = _union_bbox(pred, gt)
    pred, gt = pred[box], gt[box]
    surf_pred, surf_gt = surface_mask(pred), surface_mask(gt)

    dist_to_gt = ndimage.distance_transform_edt(~surf_gt, sampling=spacing)
    dist_to_pred = ndimage.distance_transform_edt(~surf_pred, sampling=spacing)
    return dist_to_gt[surf_pred], dist_to_pred[surf_gt]


def _empty_value(pred: np.ndarray, gt: np.ndarray) -> float:
    """Both masks empty → 0.0 (perfect agreement); only one empty → NaN (undefined)."""
    return 0.0 if not (as_binary(pred).any() or as_binary(gt).any()) else float("nan")


def hausdorff(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Sequence[float] | None = None,
    percentile: float = 100.0,
) -> float:
    """Symmetric Hausdorff distance at a given percentile.

    ``percentile=100`` is the classic (maximum) Hausdorff distance. Otherwise the
    result is the larger of the two directed percentiles, as in MONAI.
    """
    if not 0 <= percentile <= 100:
        raise ValueError(f"percentile must be in [0, 100], got {percentile}")
    d_pg, d_gp = surface_distances(pred, gt, spacing)
    if d_pg.size == 0:
        return _empty_value(pred, gt)
    return float(max(np.percentile(d_pg, percentile), np.percentile(d_gp, percentile)))


def hd95(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float] | None = None) -> float:
    """95th-percentile Hausdorff distance (robust to a few outlier voxels)."""
    return hausdorff(pred, gt, spacing, percentile=95.0)


def assd(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float] | None = None) -> float:
    """Average symmetric surface distance: mean over all surface voxels of both masks."""
    d_pg, d_gp = surface_distances(pred, gt, spacing)
    if d_pg.size == 0:
        return _empty_value(pred, gt)
    return float((d_pg.sum() + d_gp.sum()) / (d_pg.size + d_gp.size))
