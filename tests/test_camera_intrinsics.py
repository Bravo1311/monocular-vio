"""Tests for pinhole intrinsics and their EuRoC YAML adapter."""

import numpy as np
import pytest
import yaml

from monocular_vio.camera import PinholeIntrinsics
from monocular_vio.datasets.euroc import read_cam0_intrinsics


@pytest.fixture
def make_calibration(tmp_path):
    def make(updates=None):
        data = {
            "sensor_type": "camera",
            "camera_model": "pinhole",
            "resolution": [752, 480],
            "intrinsics": [458.654, 457.296, 367.215, 248.375],
        }
        if updates:
            data.update(updates)
        path = tmp_path / "mav0" / "cam0" / "sensor.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return tmp_path
    return make


def test_reads_resolution_and_parameter_order(make_calibration):
    calibration = read_cam0_intrinsics(make_calibration())
    assert (calibration.width, calibration.height) == (752, 480)
    expected = np.array([
        [458.654, 0.0, 367.215],
        [0.0, 457.296, 248.375],
        [0.0, 0.0, 1.0],
    ])
    assert calibration.K.shape == (3, 3)
    assert calibration.K.dtype == np.float64
    np.testing.assert_array_equal(calibration.K, expected)


@pytest.mark.parametrize(
    "point,expected_pixel",
    [([0.0, 0.0, 2.0], [367.215, 248.375]),
     ([0.1, -0.2, 1.0], [413.0804, 156.9158])],
)
def test_ideal_projection(make_calibration, point, expected_pixel):
    calibration = read_cam0_intrinsics(make_calibration())
    homogeneous = calibration.K @ np.array(point)
    pixel = homogeneous[:2] / homogeneous[2]
    np.testing.assert_allclose(pixel, expected_pixel, rtol=0.0, atol=1e-10)


@pytest.mark.parametrize(
    "updates,match",
    [
        ({"sensor_type": "imu"}, "sensor_type"),
        ({"camera_model": "omni"}, "camera_model"),
        ({"resolution": [0, 480]}, "positive integer"),
        ({"resolution": [752, 480.5]}, "positive integer"),
        ({"resolution": [True, 480]}, "positive integer"),
        ({"resolution": [752]}, "resolution"),
        ({"intrinsics": None}, "intrinsics"),
        ({"intrinsics": [458.654, 457.296, 367.215]}, "intrinsics"),
        ({"intrinsics": [0.0, 457.296, 367.215, 248.375]}, "positive"),
        ({"intrinsics": [458.654, -1.0, 367.215, 248.375]}, "positive"),
        ({"intrinsics": [458.654, 457.296, float("nan"), 248.375]}, "finite"),
        ({"intrinsics": [458.654, 457.296, 367.215, float("inf")]}, "finite"),
        ({"intrinsics": ["458.654", 457.296, 367.215, 248.375]}, "finite"),
    ],
)
def test_rejects_invalid_calibration(make_calibration, updates, match):
    with pytest.raises(ValueError, match=match):
        read_cam0_intrinsics(make_calibration(updates))


@pytest.mark.parametrize("text,match", [("intrinsics: [", "invalid YAML"), ("[]", "mapping")])
def test_rejects_malformed_yaml(make_calibration, text, match):
    sequence = make_calibration()
    path = sequence / "mav0" / "cam0" / "sensor.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_cam0_intrinsics(sequence)


def test_missing_calibration_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_cam0_intrinsics(tmp_path)


def test_camera_model_rejects_invalid_direct_construction():
    with pytest.raises(ValueError, match="positive"):
        PinholeIntrinsics(width=752, height=480, fx=0.0, fy=457.296, cx=367.215, cy=248.375)
