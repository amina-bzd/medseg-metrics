import math

import numpy as np
import pytest

from medseg_metrics import dice, iou, precision, sensitivity, volume


def test_overlap_on_shifted_cubes(shifted_cubes):
    a, b = shifted_cubes
    # 700 shared voxels, 1000 in each cube
    assert dice(a, b) == pytest.approx(2 * 700 / 2000)
    assert iou(a, b) == pytest.approx(700 / 1300)
    assert sensitivity(a, b) == pytest.approx(0.7)
    assert precision(a, b) == pytest.approx(0.7)


def test_identical_masks_are_perfect(shifted_cubes):
    a, _ = shifted_cubes
    assert dice(a, a) == 1.0
    assert iou(a, a) == 1.0


def test_dice_and_iou_relation(rng):
    a = rng.random((20, 20, 20)) > 0.5
    b = rng.random((20, 20, 20)) > 0.5
    d, j = dice(a, b), iou(a, b)
    assert d == pytest.approx(2 * j / (1 + j))


def test_any_nonzero_value_is_foreground():
    a = np.array([[0, 3], [7, 0]])
    b = np.array([[0, 1], [1, 0]])
    assert dice(a, b) == 1.0


def test_empty_mask_conventions():
    empty = np.zeros((5, 5, 5))
    full = np.ones((5, 5, 5))
    assert dice(empty, empty) == 1.0
    assert iou(empty, empty) == 1.0
    assert dice(full, empty) == 0.0
    assert iou(empty, full) == 0.0
    assert math.isnan(sensitivity(full, empty))  # no ground-truth foreground
    assert math.isnan(precision(empty, full))  # no predicted foreground


def test_volume_uses_spacing():
    a = np.zeros((10, 10, 10))
    a[:2, :3, :4] = 1  # 24 voxels
    assert volume(a) == 24
    assert volume(a, spacing=(2.0, 0.5, 1.5)) == pytest.approx(24 * 1.5)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="Shape mismatch"):
        dice(np.zeros((3, 3)), np.zeros((3, 4)))


@pytest.mark.parametrize("spacing", [(1.0, 1.0), (1.0, 0.0, 1.0)])
def test_bad_spacing_raises(spacing):
    with pytest.raises(ValueError):
        volume(np.zeros((3, 3, 3)), spacing)
