"""Undistortion tests using known synthetic output-to-source geometry."""

import numpy as np
import pytest

from monocular_vio.camera import PinholeIntrinsics, RadTanDistortion, undistort_image


def test_zero_distortion_preserves_pixels_and_input():
    image = np.arange(48, dtype=np.uint8).reshape(6, 8)
    original = image.copy()
    intrinsics = PinholeIntrinsics(width=8, height=6, fx=50.0, fy=60.0, cx=3.5, cy=2.5)

    result = undistort_image(image, intrinsics, RadTanDistortion(0.0, 0.0, 0.0, 0.0))

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, original)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize(
    "distortion,source_v,source_u",
    [
        # Output (u,v)=(30,30) gives normalized x=y=0.5 and r^2=0.5.
        # Radial factor = 1 - 0.3*0.5 + 0.2*0.25 = 0.9.
        # Source normalized x=y=0.45, so source pixel is (29,29).
        (RadTanDistortion(-0.3, 0.2, 0.0, 0.0), 29, 29),
        # Tangential distortion gives x_d=0.75, y_d=0.70.
        # With focal lengths 20 and principal point (20,20): source (35,34).
        (RadTanDistortion(0.0, 0.0, 0.1, 0.2), 34, 35),
    ],
)
def test_output_pixel_samples_known_raw_location(distortion, source_v, source_u):
    v, u = np.indices((41, 41))
    image = (u + 4 * v).astype(np.uint8)
    original = image.copy()
    intrinsics = PinholeIntrinsics(width=41, height=41, fx=20.0, fy=20.0, cx=20.0, cy=20.0)

    result = undistort_image(image, intrinsics, distortion)

    assert result[30, 30] == original[source_v, source_u]
    assert result[30, 30] != original[30, 30]
    assert result.shape == original.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(image, original)


def test_rejects_resolution_mismatch():
    intrinsics = PinholeIntrinsics(width=8, height=6, fx=50.0, fy=60.0, cx=3.5, cy=2.5)
    with pytest.raises(ValueError, match="calibrated shape"):
        undistort_image(np.zeros((8, 6), dtype=np.uint8), intrinsics, RadTanDistortion(0, 0, 0, 0))


@pytest.mark.parametrize(
    "image", [None, np.zeros((6, 8, 3), dtype=np.uint8), np.zeros((6, 8), dtype=np.float32)]
)
def test_rejects_non_grayscale_or_non_uint8_input(image):
    intrinsics = PinholeIntrinsics(width=8, height=6, fx=50.0, fy=60.0, cx=3.5, cy=2.5)
    with pytest.raises(ValueError, match="2D uint8"):
        undistort_image(image, intrinsics, RadTanDistortion(0, 0, 0, 0))
