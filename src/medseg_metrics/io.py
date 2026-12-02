"""Reading label images (NIfTI, MHA/MHD, NRRD) with SimpleITK."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk

EXTENSIONS = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd", ".nhdr")


def load_image(path: str | Path) -> tuple[np.ndarray, tuple[float, ...], sitk.Image]:
    """Read an image and return (array, spacing, SimpleITK image).

    The array is in SimpleITK's (z, y, x) order, so the spacing is reversed to
    match it: ``spacing[i]`` is the voxel size along ``array.shape[i]``.
    """
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    spacing = tuple(float(s) for s in reversed(image.GetSpacing()))
    return array, spacing, image


def check_same_geometry(pred: sitk.Image, gt: sitk.Image, tol: float = 1e-3) -> None:
    """Raise ValueError if two images do not share size, spacing, origin and direction."""
    problems = []
    if pred.GetSize() != gt.GetSize():
        problems.append(f"size {pred.GetSize()} vs {gt.GetSize()}")
    for name in ("Spacing", "Origin", "Direction"):
        a = np.array(getattr(pred, f"Get{name}")())
        b = np.array(getattr(gt, f"Get{name}")())
        if a.shape != b.shape or not np.allclose(a, b, atol=tol):
            problems.append(f"{name.lower()} {tuple(np.round(a, 4))} vs {tuple(np.round(b, 4))}")
    if problems:
        raise ValueError(
            "Prediction and ground truth are not on the same grid: "
            + "; ".join(problems)
            + ". Resample the prediction onto the ground-truth grid, "
            "or pass check_geometry=False if you are sure they match."
        )


def case_id(path: str | Path) -> str:
    """File name without its image extension (``case01.nii.gz`` → ``case01``)."""
    name = Path(path).name
    for ext in EXTENSIONS:
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def list_cases(folder: str | Path) -> dict[str, Path]:
    """Map case id → path for every image file directly inside ``folder``."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(EXTENSIONS))
    return {case_id(p): p for p in files}
