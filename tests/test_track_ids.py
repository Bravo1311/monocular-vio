"""Tests for preserving track identity when rows are removed."""

import numpy as np
import pytest

from monocular_vio.tracking import propagate_track_ids


def test_survivors_keep_ids_and_corresponding_new_positions():
    ids = np.array([43, 7, 91], dtype=np.int64)
    forward = np.array([[10, 20], [np.nan, np.nan], [50, 60]], dtype=np.float32)

    next_ids, next_points = propagate_track_ids(
        ids, forward, np.array([True, False, True])
    )

    np.testing.assert_array_equal(next_ids, [43, 91])
    np.testing.assert_array_equal(next_points, [[10, 20], [50, 60]])


@pytest.mark.parametrize("count", [0, 3])
def test_no_survivors_preserves_empty_shapes_and_dtypes(count):
    ids = np.arange(count, dtype=np.int64)
    forward = np.zeros((count, 2), dtype=np.float32)
    keep = np.zeros(count, dtype=bool)

    next_ids, next_points = propagate_track_ids(ids, forward, keep)

    assert next_ids.shape == (0,)
    assert next_ids.dtype == np.int64
    assert next_points.shape == (0, 2)
    assert next_points.dtype == np.float32


def test_rejects_integer_mask_that_would_select_row_numbers():
    ids = np.array([43, 7], dtype=np.int64)
    forward = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="Boolean"):
        propagate_track_ids(ids, forward, np.array([1, 0]))
