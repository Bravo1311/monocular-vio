"""Quaternion conversion and ground-truth camera positions."""

import cv2
import numpy as np
import pytest

from monocular_vio.datasets.euroc import GroundTruth
from monocular_vio.evaluation import groundtruth_camera_positions
from monocular_vio.transforms import quaternion_to_rotation


def axis_angle_quaternion(axis, angle):
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))


def test_identity_and_quarter_turn_about_z():
    np.testing.assert_allclose(quaternion_to_rotation([1, 0, 0, 0]), np.eye(3))
    R = quaternion_to_rotation(axis_angle_quaternion([0, 0, 1], np.pi / 2))
    # A quarter turn about z sends x to y: the right-hand rule fixes the sign.
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-15)


def test_matches_opencv_rodrigues_for_random_rotations():
    rng = np.random.default_rng(3)
    axes = rng.normal(size=(50, 3))
    angles = rng.uniform(-np.pi, np.pi, 50)
    q = np.array([axis_angle_quaternion(a, t) for a, t in zip(axes, angles)])
    R = quaternion_to_rotation(q)
    assert R.shape == (50, 3, 3)
    for Ri, axis, angle in zip(R, axes, angles):
        expected = cv2.Rodrigues(axis / np.linalg.norm(axis) * angle)[0]
        np.testing.assert_allclose(Ri, expected, atol=1e-12)
        np.testing.assert_allclose(Ri.T @ Ri, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(Ri), 1.0)


def test_q_and_minus_q_are_the_same_rotation():
    q = axis_angle_quaternion([1, 2, 3], 0.7)
    np.testing.assert_allclose(quaternion_to_rotation(q), quaternion_to_rotation(-q))


@pytest.mark.parametrize("q", [[1, 0, 0], [0.9, 0, 0, 0], [np.nan, 0, 0, 0]])
def test_rejects_invalid_quaternions(q):
    with pytest.raises(ValueError):
        quaternion_to_rotation(q)


def test_camera_offset_rotates_with_the_body():
    # Camera mounted 10 cm along body +x. The body yaws 90 degrees between samples.
    gt = GroundTruth(
        timestamps_ns=np.array([0, 5], dtype=np.int64),
        p_WB=np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]),
        q_WB=np.array([[1, 0, 0, 0], axis_angle_quaternion([0, 0, 1], np.pi / 2)]),
    )
    T_BS = np.eye(4)
    T_BS[:3, 3] = [0.1, 0, 0]
    p_WC = groundtruth_camera_positions(gt, T_BS)
    np.testing.assert_allclose(p_WC, [[1.1, 2.0, 3.0], [1.0, 2.1, 3.0]], atol=1e-15)


from monocular_vio.evaluation import interpolate_positions  # noqa: E402

EPOCH = 1_403_636_580_000_000_000  # realistic magnitude exposes float rounding


def test_interpolates_between_and_on_samples():
    t = EPOCH + np.array([0, 10, 20], dtype=np.int64)
    p = np.array([[0.0, 0, 0], [1.0, 2, 3], [3.0, 2, 3]])
    query = EPOCH + np.array([0, 5, 10, 13, 20], dtype=np.int64)
    out, valid = interpolate_positions(t, p, query)
    assert valid.all()
    np.testing.assert_allclose(out, [[0, 0, 0], [0.5, 1, 1.5], [1, 2, 3], [1.6, 2, 3], [3, 2, 3]])


def test_nanosecond_offsets_survive_epoch_sized_timestamps():
    # With float64 timestamps, EPOCH + 1 and EPOCH + 2 would round to the same value.
    t = EPOCH + np.array([0, 4], dtype=np.int64)
    p = np.array([[0.0, 0, 0], [4.0, 0, 0]])
    out, _ = interpolate_positions(t, p, EPOCH + np.array([1, 2, 3], dtype=np.int64))
    np.testing.assert_allclose(out[:, 0], [1, 2, 3])


def test_outside_range_and_across_gaps_are_invalid():
    ms = 1_000_000
    t = EPOCH + np.array([0, 5, 10, 60, 65], dtype=np.int64) * ms  # 50 ms dropout
    p = np.arange(15, dtype=np.float64).reshape(5, 3)
    query = EPOCH + np.array([-1, 7, 30, 62, 66], dtype=np.int64) * ms
    out, valid = interpolate_positions(t, p, query)
    np.testing.assert_array_equal(valid, [False, True, False, True, False])
    assert np.isnan(out[~valid]).all() and np.isfinite(out[valid]).all()


def test_rejects_float_timestamps():
    with pytest.raises(ValueError, match="int64"):
        interpolate_positions(np.array([0.0, 1.0]), np.zeros((2, 3)), np.array([0], dtype=np.int64))
