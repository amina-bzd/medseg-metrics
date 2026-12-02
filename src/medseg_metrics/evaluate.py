"""Per-label evaluation of arrays, image files and whole folders."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from . import metrics as m
from . import surface as s

ALL_METRICS = (
    "dice",
    "iou",
    "sensitivity",
    "precision",
    "hd",
    "hd95",
    "assd",
    "vol_pred",
    "vol_gt",
    "vol_diff",
    "vol_rel_diff",
)
DEFAULT_METRICS = ("dice", "iou", "hd95", "assd", "vol_diff", "vol_rel_diff")
_SURFACE = {"hd", "hd95", "assd"}
_VOLUME = {"vol_pred", "vol_gt", "vol_diff", "vol_rel_diff"}


def _check_metrics(metrics: Iterable[str] | None) -> tuple[str, ...]:
    if metrics is None:
        return DEFAULT_METRICS
    metrics = tuple(metrics)
    unknown = [x for x in metrics if x not in ALL_METRICS]
    if unknown:
        raise ValueError(f"Unknown metric(s) {unknown}. Choose from {list(ALL_METRICS)}")
    return metrics


def evaluate_binary(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Sequence[float] | None = None,
    metrics: Iterable[str] | None = None,
) -> dict[str, float]:
    """Compute the requested metrics for one pair of binary masks."""
    pred, gt = m.as_binary(pred), m.as_binary(gt)
    m.check_same_shape(pred, gt)
    spacing = m.check_spacing(spacing, pred.ndim)
    metrics = _check_metrics(metrics)
    out: dict[str, float] = {}

    simple = {"dice": m.dice, "iou": m.iou, "sensitivity": m.sensitivity, "precision": m.precision}
    for name, fn in simple.items():
        if name in metrics:
            out[name] = fn(pred, gt)

    if _SURFACE & set(metrics):
        d_pg, d_gp = s.surface_distances(pred, gt, spacing)
        if d_pg.size == 0:
            empty = s._empty_value(pred, gt)
            hd = h95 = mean_d = empty
        else:
            hd = float(max(d_pg.max(), d_gp.max()))
            h95 = float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))
            mean_d = float((d_pg.sum() + d_gp.sum()) / (d_pg.size + d_gp.size))
        for name, value in (("hd", hd), ("hd95", h95), ("assd", mean_d)):
            if name in metrics:
                out[name] = value

    if _VOLUME & set(metrics):
        v_pred, v_gt = m.volume(pred, spacing), m.volume(gt, spacing)
        values = {
            "vol_pred": v_pred,
            "vol_gt": v_gt,
            "vol_diff": v_pred - v_gt,
            "vol_rel_diff": float("nan") if v_gt == 0 else (v_pred - v_gt) / v_gt,
        }
        out.update({k: v for k, v in values.items() if k in metrics})

    # Keep the caller's metric order.
    return {k: out[k] for k in metrics}


def find_labels(*arrays: np.ndarray) -> list[int]:
    """Sorted non-zero labels present in any of the arrays."""
    found: set[int] = set()
    for a in arrays:
        found.update(int(v) for v in np.unique(a))
    found.discard(0)
    return sorted(found)


def evaluate(
    pred: np.ndarray,
    gt: np.ndarray,
    labels: Iterable[int] | None = None,
    spacing: Sequence[float] | None = None,
    metrics: Iterable[str] | None = None,
) -> dict[int, dict[str, float]]:
    """Evaluate a multi-label segmentation, one entry per label.

    ``labels=None`` evaluates every non-zero label found in either array.
    ``spacing`` is the voxel size along each array axis (default 1.0).
    """
    pred, gt = np.asarray(pred), np.asarray(gt)
    m.check_same_shape(pred, gt)
    labels = find_labels(gt, pred) if labels is None else [int(x) for x in labels]
    metrics = _check_metrics(metrics)
    return {lab: evaluate_binary(pred == lab, gt == lab, spacing, metrics) for lab in labels}


def evaluate_files(
    pred_path: str | Path,
    gt_path: str | Path,
    labels: Iterable[int] | None = None,
    metrics: Iterable[str] | None = None,
    check_geometry: bool = True,
) -> dict[int, dict[str, float]]:
    """Evaluate two label images on disk. The spacing is read from the ground truth."""
    from .io import check_same_geometry, load_image

    pred, _, pred_img = load_image(pred_path)
    gt, spacing, gt_img = load_image(gt_path)
    if check_geometry:
        check_same_geometry(pred_img, gt_img)
    return evaluate(pred, gt, labels=labels, spacing=spacing, metrics=metrics)


def to_rows(
    results: Mapping[int, Mapping[str, float]],
    case: str | None = None,
    label_names: Mapping[int, str] | None = None,
) -> list[dict]:
    """Flatten ``evaluate`` output into table rows (one per label)."""
    rows = []
    for label, values in results.items():
        row: dict = {} if case is None else {"case": case}
        row["label"] = label
        if label_names:
            row["label_name"] = label_names.get(label, str(label))
        row.update(values)
        rows.append(row)
    return rows


def evaluate_folders(
    pred_dir: str | Path,
    gt_dir: str | Path,
    labels: Iterable[int] | None = None,
    metrics: Iterable[str] | None = None,
    label_names: Mapping[int, str] | None = None,
    check_geometry: bool = True,
) -> list[dict]:
    """Evaluate every case in ``gt_dir`` against the file with the same name in ``pred_dir``.

    Raises FileNotFoundError if any ground-truth case has no prediction, so a
    missing file can never silently improve the average.
    """
    from .io import list_cases

    preds, gts = list_cases(pred_dir), list_cases(gt_dir)
    if not gts:
        raise FileNotFoundError(f"No image files found in {gt_dir}")
    missing = sorted(set(gts) - set(preds))
    if missing:
        raise FileNotFoundError(f"No prediction for {len(missing)} case(s): {', '.join(missing)}")
    label_list = None if labels is None else [int(x) for x in labels]
    rows: list[dict] = []
    for case in sorted(gts):
        res = evaluate_files(preds[case], gts[case], label_list, metrics, check_geometry)
        rows.extend(to_rows(res, case=case, label_names=label_names))
    return rows


def _nan_stats(values: list[float]) -> tuple[float, float, int]:
    vals = np.array([v for v in values if not math.isnan(v)], dtype=float)
    if vals.size == 0:
        return float("nan"), float("nan"), 0
    return float(vals.mean()), float(vals.std(ddof=0)), int(vals.size)


def summarize(rows: Sequence[Mapping]) -> list[dict]:
    """Mean and standard deviation per label across cases (NaN values skipped)."""
    skip = {"case", "label", "label_name"}
    by_label: dict[int, list[Mapping]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    summary = []
    for label in sorted(by_label):
        group = by_label[label]
        out: dict = {"label": label}
        if "label_name" in group[0]:
            out["label_name"] = group[0]["label_name"]
        out["n"] = len(group)
        for key in (k for k in group[0] if k not in skip):
            mean, std, _ = _nan_stats([r[key] for r in group])
            out[f"{key}_mean"] = mean
            out[f"{key}_std"] = std
        summary.append(out)
    return summary


def write_csv(rows: Sequence[Mapping], path: str | Path) -> None:
    """Write table rows to a CSV file."""
    if not rows:
        raise ValueError("Nothing to write: no rows")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
