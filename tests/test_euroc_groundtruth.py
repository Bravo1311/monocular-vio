"""Ground-truth and camera-extrinsics readers, tested with synthetic files."""

import numpy as np
import pytest
import yaml

from monocular_vio.datasets.euroc import read_cam0_extrinsics, read_groundtruth

HEADER = "#timestamp, p_x, p_y, p_z, q_w, q_x, q_y, q_z, v_x, v_y, v_z, bw_x, bw_y, bw_z, ba_x, ba_y, ba_z\n"
TAIL = ",0,0,0,0,0,0,0,0,0"  # velocity and biases, ignored by the reader


@pytest.fixture
def make_groundtruth(tmp_path):
    def make(text):
        path = tmp_path / "mav0" / "state_groundtruth_estimate0" / "data.csv"
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
        return tmp_path
    return make


def test_reads_positions_and_renormalizes_rounded_quaternions(make_groundtruth):
    sequence = make_groundtruth(
        HEADER
        + "100,1.0,2.0,3.0,1.0,0,0,0" + TAIL + "\r\n"
        + "\r\n"
        + "105,1.5,2.5,3.5,0.707107,0,0,0.707107" + TAIL + "\r\n"
    )
    gt = read_groundtruth(sequence)

    np.testing.assert_array_equal(gt.timestamps_ns, [100, 105])
    assert gt.timestamps_ns.dtype == np.int64
    np.testing.assert_array_equal(gt.p_WB, [[1, 2, 3], [1.5, 2.5, 3.5]])
    np.testing.assert_allclose(np.linalg.norm(gt.q_WB, axis=1), 1.0, atol=1e-15)
    np.testing.assert_allclose(gt.q_WB[1], [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])


def test_keeps_full_nanosecond_timestamp_precision(make_groundtruth):
    # float64 cannot represent this value exactly; int parsing must be used.
    sequence = make_groundtruth("1403636580838555649,0,0,0,1,0,0,0" + TAIL + "\n")
    assert read_groundtruth(sequence).timestamps_ns[0] == 1403636580838555649


@pytest.mark.parametrize("rows, message", [
    (["100,0,0,0,1,0,0,0" + TAIL, "100,0,0,0,1,0,0,0" + TAIL], "strictly increasing"),
    (["100,0,0,0,1,0,0,0"], "17 columns"),
    (["100,0,0,0,0.9,0,0,0" + TAIL], "unit length"),
    (["100,nan,0,0,1,0,0,0" + TAIL], "finite"),
    (["abc,0,0,0,1,0,0,0" + TAIL], r"data\.csv:2"),
])
def test_rejects_malformed_rows(make_groundtruth, rows, message):
    sequence = make_groundtruth(HEADER + "\n".join(rows) + "\n")
    with pytest.raises(ValueError, match=message):
        read_groundtruth(sequence)


def test_rejects_empty_groundtruth(make_groundtruth):
    with pytest.raises(ValueError, match="No ground-truth rows"):
        read_groundtruth(make_groundtruth(HEADER))


@pytest.fixture
def make_sensor_yaml(tmp_path):
    def make(T_BS):
        data = {"sensor_type": "camera", "camera_model": "pinhole", "T_BS": T_BS}
        path = tmp_path / "mav0" / "cam0" / "sensor.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return tmp_path
    return make


def test_reads_row_major_extrinsics(make_sensor_yaml):
    # 90 degrees about z, camera 10 cm along body x.
    matrix = [0, -1, 0, 0.1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    T_BS = read_cam0_extrinsics(make_sensor_yaml({"rows": 4, "cols": 4, "data": matrix}))
    assert T_BS.shape == (4, 4) and T_BS.dtype == np.float64
    np.testing.assert_array_equal(T_BS[:3, 3], [0.1, 0, 0])
    np.testing.assert_array_equal(T_BS[0, :3], [0, -1, 0])


@pytest.mark.parametrize("T_BS", [
    None,
    {"rows": 3, "cols": 4, "data": [0] * 12},
    {"rows": 4, "cols": 4, "data": [1, 0, 0, 0] * 3},
    {"rows": 4, "cols": 4, "data": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1]},
    {"rows": 4, "cols": 4, "data": [2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]},
    {"rows": 4, "cols": 4, "data": [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]},
])
def test_rejects_invalid_extrinsics(make_sensor_yaml, T_BS):
    with pytest.raises(ValueError, match="T_BS"):
        read_cam0_extrinsics(make_sensor_yaml(T_BS))
