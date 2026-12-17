"""LK tests with known synthetic image motion, used only as a test oracle."""

import cv2
import numpy as np
import pytest

from monocular_vio.tracking import track_lk


@pytest.fixture
def translated_pair():
    rng = np.random.default_rng(42)
    previous = cv2.GaussianBlur(
        rng.integers(0, 256, (160, 200), dtype=np.uint8), (5, 5), 0
    )
    expected_shift = np.array([3.0, -2.0], dtype=np.float32)
    transform = np.array(
        [[1.0, 0.0, expected_shift[0]], [0.0, 1.0, expected_shift[1]]],
        dtype=np.float32,
    )
    following = cv2.warpAffine(previous, transform, (200, 160))
    # Non-sorted locations exercise preservation of input row correspondence.
    points = np.array([[140, 110], [60, 50], [100, 80], [80, 100]], dtype=np.float32)
    return previous, following, points, expected_shift


def test_recovers_known_translation_and_preserves_input_order(translated_pair):
    previous, following, points, expected_shift = translated_pair
    original_image = previous.copy()
    original_points = points.copy()

    tracked, success = track_lk(previous, following, points)

    assert tracked.shape == points.shape
    assert tracked.dtype == np.float32
    assert success.shape == (len(points),)
    assert success.dtype == np.bool_
    assert success.all()
    expected = np.broadcast_to(expected_shift, points.shape)
    np.testing.assert_allclose(tracked[success] - points[success], expected, atol=0.15, rtol=0.0)
    np.testing.assert_array_equal(previous, original_image)
    np.testing.assert_array_equal(points, original_points)


def test_identical_images_give_zero_motion(translated_pair):
    previous, _, points, _ = translated_pair
    tracked, success = track_lk(previous, previous, points, max_level=0)
    assert success.all()
    np.testing.assert_allclose(tracked, points, atol=0.05, rtol=0.0)


def test_blank_images_report_failure_without_removing_rows(translated_pair):
    previous, _, points, _ = translated_pair
    blank = np.zeros_like(previous)
    tracked, success = track_lk(blank, blank, points)
    assert tracked.shape == points.shape
    assert tracked.dtype == np.float32
    assert success.shape == (len(points),)
    assert success.dtype == np.bool_
    assert not success.any()


def test_empty_points_return_empty_arrays(translated_pair):
    previous, following, _, _ = translated_pair
    tracked, success = track_lk(previous, following, np.empty((0, 2), dtype=np.float32))
    assert tracked.shape == (0, 2)
    assert tracked.dtype == np.float32
    assert success.shape == (0,)
    assert success.dtype == np.bool_


def test_single_point_keeps_array_dimensions(translated_pair):
    previous, following, points, expected_shift = translated_pair
    tracked, success = track_lk(previous, following, points[:1])
    assert tracked.shape == (1, 2)
    assert success.shape == (1,)
    assert success.dtype == np.bool_
    assert success[0]
    np.testing.assert_allclose(tracked[0] - points[0], expected_shift, atol=0.15, rtol=0.0)


def test_noncontiguous_point_array_is_supported(translated_pair):
    previous, following, points, expected_shift = translated_pair
    buffer = np.zeros((len(points), 4), dtype=np.float32)
    buffer[:, ::2] = points
    strided_points = buffer[:, ::2]
    assert not strided_points.flags.c_contiguous

    tracked, success = track_lk(previous, following, strided_points)
    assert success.all()
    expected = np.broadcast_to(expected_shift, points.shape)
    np.testing.assert_allclose(tracked - points, expected, atol=0.15, rtol=0.0)


def test_rejects_mismatched_image_sizes(translated_pair):
    previous, following, points, _ = translated_pair
    with pytest.raises(ValueError, match="same shape"):
        track_lk(previous, following[:-1], points)


@pytest.mark.parametrize(
    "image", [None, np.zeros((10, 10, 3), dtype=np.uint8),
              np.zeros((10, 10), dtype=np.float32), np.zeros((0, 10), dtype=np.uint8)],
)
def test_rejects_invalid_image_inputs(translated_pair, image):
    _, following, points, _ = translated_pair
    with pytest.raises(ValueError, match="2D uint8"):
        track_lk(image, following, points)


@pytest.mark.parametrize(
    "points,match", [(np.zeros((2, 1, 2), dtype=np.float32), "points shaped"),
                     (np.zeros((2, 2), dtype=np.float64), "float32"),
                     (np.array([[np.nan, 10.0]], dtype=np.float32), "finite")],
)
def test_rejects_invalid_points(translated_pair, points, match):
    previous, following, _, _ = translated_pair
    with pytest.raises(ValueError, match=match):
        track_lk(previous, following, points)
