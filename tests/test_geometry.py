"""Tests for associating observations across two camera frames."""

import numpy as np
import pytest

from monocular_vio.geometry import match_observations


def test_matches_shuffled_ids_and_drops_nonshared_observations():
    ids0 = np.array([4, 9, 2], dtype=np.int64)
    points0 = np.array([[40, 41], [90, 91], [20, 21]], dtype=np.float32)
    ids1 = np.array([2, 10, 4], dtype=np.int64)
    points1 = np.array([[23, 24], [100, 101], [43, 44]], dtype=np.float32)
    common, matched0, matched1 = match_observations(ids0, points0, ids1, points1)

    np.testing.assert_array_equal(common, [2, 4])
    np.testing.assert_array_equal(matched0, [[20, 21], [40, 41]])
    np.testing.assert_array_equal(matched1, [[23, 24], [43, 44]])
    assert common.dtype == np.int64
    assert matched0.dtype == matched1.dtype == np.float32


@pytest.mark.parametrize("ids1", [
    np.array([], dtype=np.int64),
    np.array([4, 5], dtype=np.int64),
])
def test_no_shared_ids_preserves_empty_shapes(ids1):
    ids0 = np.array([0, 1], dtype=np.int64)
    points0 = np.zeros((2, 2), dtype=np.float32)
    points1 = np.zeros((len(ids1), 2), dtype=np.float32)
    common, matched0, matched1 = match_observations(ids0, points0, ids1, points1)

    assert common.shape == (0,)
    assert matched0.shape == matched1.shape == (0, 2)


def test_duplicate_ids_are_rejected():
    ids = np.array([3, 3], dtype=np.int64)
    points = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="unique"):
        match_observations(ids, points, ids, points)
