"""Tests for four-parameter radial-tangential camera calibration."""

import numpy as np
import pytest
import yaml

from monocular_vio.camera import RadTanDistortion
from monocular_vio.datasets.euroc import read_cam0_distortion


@pytest.fixture
def make_distortion(tmp_path):
    def make(updates=None):
        data = {
            "sensor_type": "camera",
            "camera_model": "pinhole",
            "distortion_model": "radial-tangential",
            "distortion_coefficients": [
                -0.28340811, 0.07395907, 0.00019359, 0.0000176187114
            ],
        }
        if updates:
            data.update(updates)
        path = tmp_path / "mav0" / "cam0" / "sensor.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return tmp_path
    return make


def test_reads_named_parameters_in_opencv_order(make_distortion):
    distortion = read_cam0_distortion(make_distortion())
    expected = [-0.28340811, 0.07395907, 0.00019359, 0.0000176187114]
    assert (distortion.k1, distortion.k2, distortion.p1, distortion.p2) == tuple(expected)
    assert distortion.coefficients.shape == (4,)
    assert distortion.coefficients.dtype == np.float64
    np.testing.assert_array_equal(distortion.coefficients, expected)


def test_zero_coefficients_are_valid(make_distortion):
    sequence = make_distortion({"distortion_coefficients": [0, 0, 0, 0]})
    np.testing.assert_array_equal(read_cam0_distortion(sequence).coefficients, np.zeros(4))


@pytest.mark.parametrize("values", [None, [], [1, 2, 3], [1, 2, 3, 4, 5], "0,0,0,0"])
def test_rejects_wrong_coefficient_structure(make_distortion, values):
    sequence = make_distortion({"distortion_coefficients": values})
    with pytest.raises(ValueError, match="exactly 4 values"):
        read_cam0_distortion(sequence)


@pytest.mark.parametrize(
    "values", [[float("nan"), 0, 0, 0], [0, float("inf"), 0, 0],
               [0, 0, True, 0], [0, 0, 0, "0"]],
)
def test_rejects_nonfinite_or_nonnumeric_coefficients(make_distortion, values):
    sequence = make_distortion({"distortion_coefficients": values})
    with pytest.raises(ValueError, match=r"sensor\.yaml: .*finite real number"):
        read_cam0_distortion(sequence)


def test_rejects_unsupported_distortion_model(make_distortion):
    sequence = make_distortion({"distortion_model": "equidistant"})
    with pytest.raises(ValueError, match="distortion_model"):
        read_cam0_distortion(sequence)


def test_missing_calibration_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_cam0_distortion(tmp_path)


def test_direct_model_construction_validates_parameters():
    with pytest.raises(ValueError, match="finite real number"):
        RadTanDistortion(k1=0.0, k2=0.0, p1=0.0, p2=float("nan"))
