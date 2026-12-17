"""Detector behavior tests using synthetic images; no EuRoC download needed."""

import numpy as np
import pytest

from monocular_vio.features import detect_shi_tomasi


def checkerboard():
    v, u = np.indices((100, 120))
    return (((u // 10 + v // 10) % 2) * 255).astype(np.uint8)


def test_finds_rectangle_corners_in_u_v_order():
    image = np.zeros((70, 90), dtype=np.uint8)
    image[15:46, 20:66] = 255
    points = detect_shi_tomasi(
        image, max_corners=10, quality_level=0.05, min_distance=10.0, block_size=3
    )

    assert points.shape == (4, 2)
    assert points.dtype == np.float32
    expected = np.array([[20, 15], [65, 15], [20, 45], [65, 45]], dtype=np.float32)
    # Ignore return order and allow small offsets from the integration window.
    distances = np.linalg.norm(expected[:, None, :] - points[None, :, :], axis=2)
    assert np.all(distances.min(axis=1) <= 2.0)


def test_blank_image_returns_empty_coordinate_array():
    points = detect_shi_tomasi(np.zeros((70, 90), dtype=np.uint8))
    assert points.shape == (0, 2)
    assert points.dtype == np.float32


def test_respects_corner_budget():
    points = detect_shi_tomasi(checkerboard(), max_corners=5, min_distance=5.0, block_size=3)
    assert points.shape == (5, 2)


def test_respects_minimum_spatial_separation():
    minimum_distance = 18.0
    points = detect_shi_tomasi(
        checkerboard(), max_corners=100, min_distance=minimum_distance, block_size=3
    )
    assert len(points) > 1
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() >= minimum_distance - 1e-4


@pytest.mark.parametrize(
    "image",
    [None, np.zeros((10, 10, 3), dtype=np.uint8),
     np.zeros((10, 10), dtype=np.float32), np.zeros((0, 10), dtype=np.uint8)],
)
def test_rejects_invalid_image_input(image):
    with pytest.raises(ValueError, match="nonempty 2D uint8"):
        detect_shi_tomasi(image)


def test_nondefault_block_size_changes_corner_response():
    # On a filled rectangle, a larger integration window moves the maxima
    # inward. Comparing point sets avoids relying on the detector's return order.
    image = np.zeros((70, 90), dtype=np.uint8)
    image[15:46, 20:66] = 255
    small = detect_shi_tomasi(
        image, max_corners=10, quality_level=0.05, min_distance=10.0, block_size=3
    )
    large = detect_shi_tomasi(
        image, max_corners=10, quality_level=0.05, min_distance=10.0, block_size=7
    )

    assert small.shape == large.shape == (4, 2)
    distances = np.linalg.norm(large[:, None, :] - small[None, :, :], axis=2)
    assert np.all(distances.min(axis=1) > 1.0), "block_size must affect the response window"
