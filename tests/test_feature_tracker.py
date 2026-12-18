"""Check initialization of the stateful feature tracker."""

import numpy as np
import pytest

import monocular_vio.feature_tracker as tracker_module
from monocular_vio.feature_tracker import FeatureTracker


def test_first_frame_initializes_aligned_ids_points_and_image():
    image = np.zeros((80, 100), dtype=np.uint8)
    image[20:40, 30:50] = 255
    tracker = FeatureTracker(max_corners=2)

    ids, points = tracker.initialize(image)

    np.testing.assert_array_equal(ids, [0, 1])
    assert ids.dtype == np.int64
    assert points.shape == (2, 2)
    assert points.dtype == np.float32
    np.testing.assert_array_equal(tracker.previous_ids, ids)
    np.testing.assert_array_equal(tracker.previous_points, points)
    np.testing.assert_array_equal(tracker.previous_image, image)
    assert tracker.next_id == 2

    # Later caller-side edits must not change the stored tracking state.
    ids[:] = -1
    points[:] = 0
    image[:] = 0
    assert tracker.previous_image.max() == 255
    np.testing.assert_array_equal(tracker.previous_ids, [0, 1])
    assert np.all(tracker.previous_points > 0)


def test_featureless_first_frame_is_initialized_with_empty_observations():
    tracker = FeatureTracker()
    ids, points = tracker.initialize(np.zeros((60, 80), dtype=np.uint8))
    assert ids.shape == (0,)
    assert points.shape == (0, 2)
    assert tracker.previous_image is not None
    assert tracker.next_id == 0


def test_cannot_reinitialize_and_reset_identity():
    tracker = FeatureTracker()
    image = np.zeros((60, 80), dtype=np.uint8)
    tracker.initialize(image)
    with pytest.raises(RuntimeError, match="already initialized"):
        tracker.initialize(image)


def test_invalid_image_leaves_tracker_uninitialized():
    tracker = FeatureTracker()
    with pytest.raises(ValueError, match="2D uint8"):
        tracker.initialize(np.zeros((60, 80, 3), dtype=np.uint8))
    assert tracker.previous_image is None
    assert tracker.next_id == 0


def test_zero_budget_is_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        FeatureTracker(max_corners=0)


def test_update_replenishes_lost_tracks_with_fresh_ids(monkeypatch):
    first = np.zeros((120, 160), dtype=np.uint8)
    first[20:40, 20:40] = 255
    second = first.copy()
    second[80:100, 110:130] = 255
    tracker = FeatureTracker(max_corners=4)
    initial_ids, initial_points = tracker.initialize(first)
    np.testing.assert_array_equal(initial_ids, [0, 1, 2, 3])
    keep = np.array([True, False, True, False])

    def controlled_flow(previous, current, points, **kwargs):
        np.testing.assert_array_equal(previous, first)
        np.testing.assert_array_equal(current, second)
        np.testing.assert_array_equal(points, initial_points)
        return points.copy(), keep.copy(), np.zeros(4, dtype=np.float32)

    monkeypatch.setattr(tracker_module, "track_lk_forward_backward", controlled_flow)
    ids, points = tracker.update(second)
    np.testing.assert_array_equal(ids, [0, 2, 4, 5])
    np.testing.assert_array_equal(points[:2], initial_points[keep])
    mask = tracker_module.build_detection_mask(second.shape, initial_points[keep], 15)
    uv = np.rint(points[2:]).astype(int)
    assert np.all(mask[uv[:, 1], uv[:, 0]] != 0)
    assert tracker.next_id == 6
    np.testing.assert_array_equal(tracker.previous_image, second)
    np.testing.assert_array_equal(tracker.previous_ids, ids)
    np.testing.assert_array_equal(tracker.previous_points, points)


def test_update_at_full_budget_skips_detection(monkeypatch):
    image = np.zeros((100, 120), dtype=np.uint8)
    image[20:40, 20:40] = 255
    tracker = FeatureTracker(max_corners=4)
    initial_ids, initial_points = tracker.initialize(image)

    def unexpected_detection(*args, **kwargs):
        pytest.fail("Detection should be skipped when the budget is full")

    monkeypatch.setattr(tracker_module, "detect_shi_tomasi", unexpected_detection)
    ids, points = tracker.update(image.copy())
    np.testing.assert_array_equal(ids, initial_ids)
    np.testing.assert_allclose(points, initial_points, atol=0.05, rtol=0.0)
    assert tracker.next_id == 4


def test_update_can_recover_from_featureless_initial_frame():
    image = np.zeros((100, 120), dtype=np.uint8)
    tracker = FeatureTracker(max_corners=4)
    tracker.initialize(image)
    image[20:40, 20:40] = 255

    ids, points = tracker.update(image)

    np.testing.assert_array_equal(ids, [0, 1, 2, 3])
    assert points.shape == (4, 2)
    assert tracker.next_id == 4


def test_update_requires_initialization():
    with pytest.raises(RuntimeError, match="Initialize"):
        FeatureTracker().update(np.zeros((60, 80), dtype=np.uint8))


def test_invalid_update_leaves_state_unchanged():
    tracker = FeatureTracker()
    image = np.zeros((60, 80), dtype=np.uint8)
    image[10:30, 20:40] = 255
    before_ids, before_points = tracker.initialize(image)
    before_counter = tracker.next_id

    with pytest.raises(ValueError, match="same shape"):
        tracker.update(image[:-1])

    np.testing.assert_array_equal(tracker.previous_image, image)
    np.testing.assert_array_equal(tracker.previous_ids, before_ids)
    np.testing.assert_array_equal(tracker.previous_points, before_points)
    assert tracker.next_id == before_counter
