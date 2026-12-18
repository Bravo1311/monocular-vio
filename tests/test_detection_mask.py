"""Tests for excluding candidate corners around surviving tracks."""

import numpy as np
import pytest

from monocular_vio.features import build_detection_mask, detect_shi_tomasi


def test_empty_point_set_leaves_all_pixels_eligible():
    mask = build_detection_mask((12, 19), np.empty((0, 2), dtype=np.float32), 3)
    assert mask.shape == (12, 19)
    assert mask.dtype == np.uint8
    assert np.all(mask == 255)


def test_disks_use_u_v_order_and_exclude_their_interior():
    points = np.array([[14.7, 4.2], [5.1, 10.1]], dtype=np.float32)
    mask = build_detection_mask((16, 23), points, 3)

    assert mask[4, 15] == mask[10, 5] == 0
    assert mask[5, 16] == mask[11, 6] == 0
    assert mask[4, 19] == mask[15, 4] == 255


def test_disk_at_image_edge_clips_without_wrapping():
    points = np.array([[0, 0]], dtype=np.float32)
    mask = build_detection_mask((12, 19), points, 3)

    assert mask[0, 0] == mask[0, 3] == mask[3, 0] == 0
    assert mask[0, 4] == mask[-1, -1] == 255


def test_detector_respects_excluded_corner_locations():
    image = np.zeros((100, 120), dtype=np.uint8)
    image[20:40, 20:40] = 255
    image[60:80, 80:100] = 255
    corners = detect_shi_tomasi(image, min_distance=5, block_size=3)
    assert len(corners) == 8
    left = corners[corners[:, 0] < 60]
    mask = build_detection_mask(image.shape, left, 5)
    remaining = detect_shi_tomasi(image, min_distance=5, block_size=3, mask=mask)
    assert remaining.shape == (4, 2)
    assert np.all(remaining[:, 0] > 60)
    np.testing.assert_array_equal(image[20:40, 20:40], 255)


def test_detector_returns_no_corners_with_black_mask():
    image = np.zeros((60, 80), dtype=np.uint8)
    image[10:30, 20:40] = 255
    assert len(detect_shi_tomasi(image)) > 0
    points = detect_shi_tomasi(image, mask=np.zeros_like(image))
    assert points.shape == (0, 2)
    assert points.dtype == np.float32


@pytest.mark.parametrize("mask", [
    np.ones((30, 40), dtype=bool),
    np.ones((40, 30), dtype=np.uint8),
])
def test_detector_rejects_invalid_mask(mask):
    image = np.zeros((30, 40), dtype=np.uint8)
    with pytest.raises(ValueError, match="uint8 mask"):
        detect_shi_tomasi(image, mask=mask)
