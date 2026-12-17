"""Tests for preserving track identity when rows are removed."""

import numpy as np
import pytest

from monocular_vio.tracking import allocate_track_ids, propagate_track_ids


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


def test_allocation_continues_after_tracks_are_dropped():
    initial, next_id = allocate_track_ids(count=3, next_id=0)
    active, _ = propagate_track_ids(
        initial, np.zeros((3, 2), dtype=np.float32), np.array([True, False, False])
    )
    fresh, next_id = allocate_track_ids(count=2, next_id=next_id)

    np.testing.assert_array_equal(initial, [0, 1, 2])
    np.testing.assert_array_equal(active, [0])
    np.testing.assert_array_equal(fresh, [3, 4])
    assert fresh.dtype == np.int64
    assert next_id == 5


def test_zero_new_tracks_leaves_counter_in_place():
    fresh, next_id = allocate_track_ids(count=0, next_id=7)
    assert fresh.shape == (0,)
    assert fresh.dtype == np.int64
    assert next_id == 7


def test_int64_limit_does_not_wrap_or_reuse_ids():
    limit = 2**63
    fresh, next_id = allocate_track_ids(count=2, next_id=limit - 2)
    assert fresh.tolist() == [limit - 2, limit - 1]
    assert type(next_id) is int
    assert next_id == limit
    with pytest.raises(OverflowError, match="int64 range"):
        allocate_track_ids(count=1, next_id=next_id)
