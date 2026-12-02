import math

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial.distance import cdist

from medseg_metrics import assd, hausdorff, hd95, surface_distances
from medseg_metrics.surface import surface_mask


def brute_force_distances(a, b, spacing):
    """Reference implementation: all pairwise distances between surface voxels."""
    pa = np.argwhere(surface_mask(a)) * np.asarray(spacing)
    pb = np.argwhere(surface_mask(b)) * np.asarray(spacing)
    d = cdist(pa, pb)
    return d.min(axis=1), d.min(axis=0)


def random_blob(rng, shape, threshold=0.55):
    noise = ndimage.gaussian_filter(rng.random(shape), sigma=1.5)
    return noise > np.quantile(noise, threshold)


def test_surface_of_solid_cube():
    a = np.zeros((8, 8, 8), bool)
    a[2:6, 2:6, 2:6] = True  # 4³ = 64 voxels, 2³ = 8 inside
    assert surface_mask(a).sum() == 56


def test_voxels_on_image_border_are_surface():
    a = np.ones((3, 3, 3), bool)
    assert surface_mask(a).sum() == 26  # all but the centre voxel


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (2.0, 1.0, 0.5)])
def test_hausdorff_of_shifted_cubes(shifted_cubes, spacing):
    a, b = shifted_cubes
    # The cubes are shifted 3 voxels along axis 0, so HD = 3 × spacing[0].
    assert hausdorff(a, b, spacing) == pytest.approx(3 * spacing[0])
    assert hd95(a, b, spacing) <= hausdorff(a, b, spacing)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_brute_force_reference(seed):
    rng = np.random.default_rng(seed)
    spacing = (1.5, 0.8, 1.2)
    a = random_blob(rng, (14, 16, 12))
    b = random_blob(rng, (14, 16, 12))
    ref_ab, ref_ba = brute_force_distances(a, b, spacing)

    d_ab, d_ba = surface_distances(a, b, spacing)
    np.testing.assert_allclose(np.sort(d_ab), np.sort(ref_ab))
    np.testing.assert_allclose(np.sort(d_ba), np.sort(ref_ba))

    assert hausdorff(a, b, spacing) == pytest.approx(max(ref_ab.max(), ref_ba.max()))
    assert hd95(a, b, spacing) == pytest.approx(max(np.percentile(ref_ab, 95), np.percentile(ref_ba, 95)))
    expected_assd = (ref_ab.sum() + ref_ba.sum()) / (ref_ab.size + ref_ba.size)
    assert assd(a, b, spacing) == pytest.approx(expected_assd)


def test_metrics_are_symmetric(rng):
    a = random_blob(rng, (16, 16, 16))
    b = random_blob(rng, (16, 16, 16))
    for fn in (hausdorff, hd95, assd):
        assert fn(a, b) == pytest.approx(fn(b, a))


def test_identical_masks_have_zero_distance(shifted_cubes):
    a, _ = shifted_cubes
    assert hausdorff(a, a) == 0.0
    assert assd(a, a) == 0.0


def test_empty_mask_conventions():
    empty = np.zeros((6, 6, 6), bool)
    blob = np.zeros((6, 6, 6), bool)
    blob[2:4, 2:4, 2:4] = True
    for fn in (hausdorff, hd95, assd):
        assert fn(empty, empty) == 0.0
        assert math.isnan(fn(blob, empty))
        assert math.isnan(fn(empty, blob))


def test_works_in_2d():
    a = np.zeros((20, 20), bool)
    b = np.zeros((20, 20), bool)
    a[5:10, 5:10] = True
    b[5:10, 9:14] = True  # shifted 4 pixels along axis 1
    assert hausdorff(a, b, spacing=(1.0, 0.5)) == pytest.approx(2.0)


def test_invalid_percentile_raises(shifted_cubes):
    a, b = shifted_cubes
    with pytest.raises(ValueError):
        hausdorff(a, b, percentile=120)
