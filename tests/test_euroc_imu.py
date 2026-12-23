"""EuRoC IMU reader, noise parameters and interval selection (lesson 9.1)."""

import numpy as np
import pytest
import yaml

from monocular_vio.datasets.euroc import ImuData, imu_between, read_imu, read_imu_noise

HEADER = "#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n"
IDENTITY = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]
NOISE = {
    "sensor_type": "imu", "rate_hz": 200,
    "gyroscope_noise_density": 1.6968e-04, "gyroscope_random_walk": 1.9393e-05,
    "accelerometer_noise_density": 2.0e-3, "accelerometer_random_walk": 3.0e-3,
    "T_BS": {"cols": 4, "rows": 4, "data": IDENTITY},
}


@pytest.fixture
def make_imu(tmp_path):
    def make(csv_text=None, noise=None):
        folder = tmp_path / "mav0" / "imu0"
        folder.mkdir(parents=True, exist_ok=True)
        if csv_text is not None:
            (folder / "data.csv").write_text(csv_text, encoding="utf-8")
        if noise is not None:
            (folder / "sensor.yaml").write_text(yaml.safe_dump(noise), encoding="utf-8")
        return tmp_path
    return make


def test_reads_gyro_and_accel_with_full_timestamp_precision(make_imu):
    sequence = make_imu(HEADER
                        + "1403636579758555392,-0.1,0.15,0.03,8.15,-0.38,-2.40\r\n"
                        + "\r\n"
                        + "1403636579763555584,-0.09,0.14,0.02,8.03,-0.41,-2.41\r\n")
    imu = read_imu(sequence)

    assert len(imu) == 2
    assert imu.timestamps_ns.dtype == np.int64
    assert imu.timestamps_ns[0] == 1403636579758555392        # not rounded through float
    np.testing.assert_array_equal(imu.gyro[0], [-0.1, 0.15, 0.03])
    np.testing.assert_array_equal(imu.accel[1], [8.03, -0.41, -2.41])


@pytest.mark.parametrize("rows, message", [
    (["100,0,0,0,0,0,9.8", "100,0,0,0,0,0,9.8"], "strictly increasing"),
    (["100,0,0,0,0,0"], "7 columns"),
    (["100,0,nan,0,0,0,9.8"], "finite"),
    (["abc,0,0,0,0,0,9.8"], r"data\.csv:2"),
])
def test_rejects_malformed_rows(make_imu, rows, message):
    with pytest.raises(ValueError, match=message):
        read_imu(make_imu(HEADER + "\n".join(rows) + "\n"))


def test_rejects_empty_imu_file(make_imu):
    with pytest.raises(ValueError, match="No IMU rows"):
        read_imu(make_imu(HEADER))


def test_reads_noise_parameters(make_imu):
    noise = read_imu_noise(make_imu(noise=NOISE))
    assert noise.gyro_noise_density == pytest.approx(1.6968e-04)
    assert noise.gyro_random_walk == pytest.approx(1.9393e-05)
    assert noise.accel_noise_density == pytest.approx(2.0e-3)
    assert noise.accel_random_walk == pytest.approx(3.0e-3)
    assert noise.rate_hz == 200


@pytest.mark.parametrize("change, message", [
    ({"sensor_type": "camera"}, "sensor_type"),
    ({"gyroscope_noise_density": None}, "gyroscope_noise_density"),
    ({"accelerometer_random_walk": -1.0}, "accelerometer_random_walk"),
    ({"T_BS": {"cols": 4, "rows": 4, "data": [2.0] + IDENTITY[1:]}}, "identity"),
])
def test_rejects_invalid_noise_files(make_imu, change, message):
    with pytest.raises(ValueError, match=message):
        read_imu_noise(make_imu(noise={**NOISE, **change}))


def _imu(times):
    times = np.asarray(times, dtype=np.int64)
    values = np.arange(3 * len(times), dtype=np.float64).reshape(-1, 3)
    return ImuData(times, values, values + 100)


def test_between_takes_the_sample_holding_at_t0_up_to_the_last_before_t1():
    imu = _imu([0, 5, 10, 15, 20, 25])
    window = imu_between(imu, 7, 18)              # 5 holds over [7, 10); 15 over [15, 18)
    np.testing.assert_array_equal(window.timestamps_ns, [5, 10, 15])
    np.testing.assert_array_equal(window.gyro, imu.gyro[1:4])
    np.testing.assert_array_equal(window.accel, imu.accel[1:4])


def test_between_with_both_ends_on_samples():
    imu = _imu([0, 5, 10, 15, 20])
    np.testing.assert_array_equal(imu_between(imu, 5, 15).timestamps_ns, [5, 10])


@pytest.mark.parametrize("t0, t1", [(10, 10), (12, 8), (-1, 10), (5, 21)])
def test_between_rejects_empty_or_uncovered_intervals(t0, t1):
    with pytest.raises(ValueError):
        imu_between(_imu([0, 5, 10, 15, 20]), t0, t1)
