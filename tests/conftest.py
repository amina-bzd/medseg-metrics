import numpy as np
import pytest


def cube(shape=(30, 30, 30), start=(5, 5, 5), size=10, label=1):
    """Array of zeros with a cube of ``label`` starting at ``start``."""
    a = np.zeros(shape, dtype=np.uint8)
    sl = tuple(slice(s, s + size) for s in start)
    a[sl] = label
    return a


@pytest.fixture
def shifted_cubes():
    """Two 10³ cubes, the second shifted by 3 voxels along axis 0 (overlap 700 voxels)."""
    return cube(start=(5, 5, 5)), cube(start=(8, 5, 5))


@pytest.fixture
def rng():
    return np.random.default_rng(42)
