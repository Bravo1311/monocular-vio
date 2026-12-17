"""Image decoding tests with small synthetic PNG files."""

import cv2
import numpy as np
import pytest

from monocular_vio.datasets.euroc import CameraRecord, load_grayscale


def test_grayscale_png_preserves_pixels_shape_and_dtype(tmp_path):
    expected = np.array([[0, 30, 255], [7, 100, 200]], dtype=np.uint8)
    path = tmp_path / "gray.png"
    assert cv2.imwrite(str(path), expected)

    image = load_grayscale(CameraRecord(timestamp_ns=1, image_path=path))

    assert image.shape == (2, 3)
    assert image.dtype == np.uint8
    np.testing.assert_array_equal(image, expected)


def test_color_png_is_loaded_as_single_channel(tmp_path):
    # Equal B, G, R values avoid relying on a particular grayscale formula.
    color = np.full((2, 3, 3), 73, dtype=np.uint8)
    path = tmp_path / "color.png"
    assert cv2.imwrite(str(path), color)

    image = load_grayscale(CameraRecord(timestamp_ns=1, image_path=path))

    assert image.shape == (2, 3)
    assert image.dtype == np.uint8
    assert np.all(image == 73)


def test_missing_image_raises_file_not_found(tmp_path):
    record = CameraRecord(timestamp_ns=1, image_path=tmp_path / "missing.png")
    with pytest.raises(FileNotFoundError, match="missing.png"):
        load_grayscale(record)


def test_corrupt_image_raises_value_error(tmp_path):
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"not an encoded image")
    record = CameraRecord(timestamp_ns=1, image_path=path)
    with pytest.raises(ValueError, match="corrupt.png"):
        load_grayscale(record)
