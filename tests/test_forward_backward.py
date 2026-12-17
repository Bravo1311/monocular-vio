"""Round-trip consistency tests with real synthetic flow and controlled failures."""

import cv2
import numpy as np
import pytest

import monocular_vio.tracking as tracking


@pytest.fixture
def synthetic_pair():
    rng = np.random.default_rng(42)
    previous = cv2.GaussianBlur(
        rng.integers(0, 256, (160, 200), dtype=np.uint8), (5, 5), 0
    )
    transform = np.array([[1, 0, 3], [0, 1, -2]], dtype=np.float32)
    following = cv2.warpAffine(previous, transform, (200, 160))
    points = np.array([[140, 110], [60, 50], [100, 80], [80, 100]], dtype=np.float32)
    return previous, following, points


def test_synthetic_translation_passes_round_trip(synthetic_pair):
    previous, following, points = synthetic_pair
    forward, keep, error = tracking.track_lk_forward_backward(previous, following, points)
    assert forward.shape == points.shape
    assert forward.dtype == np.float32
    assert keep.shape == error.shape == (len(points),)
    assert keep.dtype == np.bool_
    assert error.dtype == np.float32
    assert keep.all()
    assert np.all(error < 0.15)
    expected = np.broadcast_to(np.array([3, -2]), points.shape)
    np.testing.assert_allclose(forward - points, expected, atol=0.15, rtol=0.0)


def test_single_point_retains_dimensions(synthetic_pair):
    previous, following, points = synthetic_pair
    forward, keep, error = tracking.track_lk_forward_backward(previous, following, points[:1])
    assert forward.shape == (1, 2)
    assert keep.shape == error.shape == (1,)
    assert keep[0]
    assert error[0] < 0.15


def test_empty_input_and_zero_threshold_are_supported(synthetic_pair):
    previous, following, _ = synthetic_pair
    points = np.empty((0, 2), dtype=np.float32)
    forward, keep, error = tracking.track_lk_forward_backward(
        previous, following, points, fb_threshold=0.0
    )
    assert forward.shape == (0, 2)
    assert keep.shape == error.shape == (0,)
    assert error.dtype == np.float32


def test_textureless_images_reject_all_tracks(synthetic_pair):
    previous, _, points = synthetic_pair
    blank = np.zeros_like(previous)
    forward, keep, error = tracking.track_lk_forward_backward(blank, blank, points)
    assert forward.shape == points.shape
    assert not keep.any()
    assert np.isinf(error).all()


def test_failures_threshold_boundary_and_original_row_mapping(monkeypatch):
    previous = np.zeros((100, 100), dtype=np.uint8)
    following = np.ones_like(previous)
    points = np.array(
        [[10, 10], [20, 20], [30, 30], [40, 40], [50, 50],
         [60, 60], [70, 70], [80, 80], [-1, 90]], dtype=np.float32,
    )
    forward = points + np.array([1, 0], dtype=np.float32)
    forward[1] = [100, 20]  # Right boundary is outside the image.
    forward_status = np.array([False, True, True, True, True, True, True, True, True])
    eligible_indices = np.array([2, 3, 4, 5, 6, 7])
    backward = np.array(
        [[30, 30], [41, 40], [51.5, 50], [60.3, 60.4], [100, 70], [np.nan, 80]],
        dtype=np.float32,
    )
    backward_status = np.array([False, True, True, True, True, True])
    calls = []

    def fake_lk(first, second, input_points, *, window_size, max_level):
        assert window_size == (11, 11)
        assert max_level == 1
        calls.append(input_points.copy())
        if len(calls) == 1:
            assert first is previous and second is following
            np.testing.assert_array_equal(input_points, points)
            return forward.copy(), forward_status.copy()
        assert len(calls) == 2
        assert first is following and second is previous
        np.testing.assert_array_equal(input_points, forward[eligible_indices])
        return backward.copy(), backward_status.copy()

    # Controlled solver outputs isolate filter logic from image-matching behavior.
    monkeypatch.setattr(tracking, "track_lk", fake_lk)
    result, keep, error = tracking.track_lk_forward_backward(
        previous, following, points, fb_threshold=1.0, window_size=(11, 11), max_level=1
    )
    assert len(calls) == 2
    np.testing.assert_array_equal(result, forward)
    np.testing.assert_array_equal(keep, [False, False, False, True, False, True, False, False, False])
    np.testing.assert_allclose(error[[3, 4, 5]], [1.0, 1.5, 0.5], atol=1e-5, rtol=0.0)
    assert np.isinf(error[[0, 1, 2, 6, 7, 8]]).all()


def test_skips_backward_when_no_forward_track_is_eligible(monkeypatch):
    image = np.zeros((20, 20), dtype=np.uint8)
    points = np.array([[5, 5]], dtype=np.float32)
    calls = []

    def fake_lk(*args, **kwargs):
        calls.append(True)
        assert len(calls) == 1, "No backward call should be made"
        return np.array([[np.nan, 5]], dtype=np.float32), np.array([True])

    monkeypatch.setattr(tracking, "track_lk", fake_lk)
    _, keep, error = tracking.track_lk_forward_backward(image, image, points)
    assert not keep.any()
    assert np.isinf(error).all()


def test_all_backward_failures_return_false_and_infinity(monkeypatch):
    image = np.zeros((20, 20), dtype=np.uint8)
    points = np.array([[5, 5]], dtype=np.float32)
    calls = []

    def fake_lk(*args, **kwargs):
        calls.append(True)
        return points.copy(), np.array([len(calls) == 1])

    monkeypatch.setattr(tracking, "track_lk", fake_lk)
    _, keep, error = tracking.track_lk_forward_backward(image, image, points)
    assert len(calls) == 2
    assert not keep.any()
    assert np.isinf(error).all()


@pytest.mark.parametrize("threshold", [-0.1, np.nan, np.inf, "1.0", True])
def test_rejects_invalid_threshold(synthetic_pair, threshold):
    previous, following, points = synthetic_pair
    with pytest.raises(ValueError, match="finite nonnegative"):
        tracking.track_lk_forward_backward(previous, following, points, fb_threshold=threshold)
