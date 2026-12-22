"""The C++ backend driven from Python through gtsam_vio_py (lesson 8.4).

Runs only where the module is built (inside the Docker image, after colcon
build and ``source /ws/install/setup.bash``); skipped elsewhere.

A synthetic sideways flight in the frontend's conventions: world-to-camera
poses, EuRoC-sized nanosecond timestamps and non-consecutive frame indices,
so every boundary conversion is exercised.
"""

import cv2
import numpy as np
import pytest

pytest.importorskip("gtsam_vio_py")

from monocular_vio.backend import Backend, _arrays  # noqa: E402
from monocular_vio.keyframes import Keyframe  # noqa: E402
from monocular_vio.vo import Pose  # noqa: E402

K = np.array([[458.0, 0.0, 376.0], [0.0, 458.0, 240.0], [0.0, 0.0, 1.0]])
T0_NS = 1_403_636_579_763_555_584  # an EuRoC MH_01 timestamp
KEYFRAMES = 25
FRAME_STEP = 7  # frame indices 0, 7, 14, ...


def _scene(seed=3):
    """True world-to-camera poses, landmarks and exact pixels of a sideways flight."""
    rng = np.random.default_rng(seed)
    centers = [np.array([0.12 * k, 0.02 * np.sin(k), 0.0]) for k in range(KEYFRAMES)]
    rotations = [cv2.Rodrigues(np.array([0.0, 0.02 * np.sin(0.5 * k), 0.0]))[0] for k in range(KEYFRAMES)]
    poses = [Pose(R, -R @ c) for R, c in zip(rotations, centers)]  # world -> camera
    xyz = rng.uniform([-3.0, -1.5, 4.0], [0.12 * KEYFRAMES + 3.0, 1.5, 8.0], (600, 3))
    observations = []
    for pose in poses:
        cam = xyz @ pose.R.T + pose.t
        uv = cam[:, :2] / cam[:, 2:] * K[0, 0] + K[:2, 2]
        visible = (cam[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 752) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
        observations.append({int(j): uv[j].copy() for j in np.flatnonzero(visible)})
    return poses, xyz, observations


def _perturbed(pose, rng, rotation=0.01, position=0.02):
    """A PnP-like guess: the true pose a little off."""
    R = cv2.Rodrigues(rng.uniform(-rotation, rotation, 3))[0] @ pose.R
    center = pose.center + rng.uniform(-position, position, 3)
    return Pose(R, -R @ center)


def _keyframe(k, pose, observations):
    return Keyframe(FRAME_STEP * k, T0_NS + 200_000_000 * k, pose, observations)


def _bootstrap_landmarks(xyz, observations, rng):
    """The frontend's bootstrap points: tracks seen by both bootstrap keyframes, 5 cm off."""
    both = observations[0].keys() & observations[1].keys()
    return {j: xyz[j] + rng.normal(0.0, 0.05, 3) for j in both}


def _bootstrapped(poses, xyz, observations, rng):
    backend = Backend(K, lag_s=2.0)
    assert backend.add(_keyframe(0, poses[0], observations[0])) is None
    landmarks = _bootstrap_landmarks(xyz, observations, rng)
    assert backend.add(_keyframe(1, poses[1], observations[1]), landmarks) is None
    return backend


def test_bootstrap_pose_comes_back_in_the_frontend_convention():
    poses, xyz, observations = _scene()
    backend = _bootstrapped(poses, xyz, observations, np.random.default_rng(0))
    assert backend.initialized
    # X(0) carries a 1e-6 prior: it must come back exactly as given, world -> camera.
    first = backend.pose(0)
    np.testing.assert_allclose(first.R, poses[0].R, atol=1e-6)
    np.testing.assert_allclose(first.t, poses[0].t, atol=1e-6)


def test_flight_recovers_the_true_poses():
    poses, xyz, observations = _scene()
    rng = np.random.default_rng(1)
    backend = _bootstrapped(poses, xyz, observations, rng)
    created = 0
    for k in range(2, KEYFRAMES):
        stats = backend.add(_keyframe(k, _perturbed(poses[k], rng), observations[k]))
        assert stats["observations_used"] >= 6
        created += stats["landmarks_created"]
    assert created > 50
    checked = 0
    for k in range(KEYFRAMES):
        if not backend.has_pose(FRAME_STEP * k):
            continue
        estimate = backend.pose(FRAME_STEP * k)
        assert np.linalg.norm(estimate.center - poses[k].center) < 0.01, f"keyframe {k}"
        np.testing.assert_allclose(estimate.R, poses[k].R, atol=1e-3)
        checked += 1
    assert checked >= 5


def test_landmarks_come_back_in_world_coordinates():
    poses, xyz, observations = _scene()
    rng = np.random.default_rng(2)
    backend = _bootstrapped(poses, xyz, observations, rng)
    for k in range(2, 6):
        backend.add(_keyframe(k, _perturbed(poses[k], rng), observations[k]))
    j = next(j for j in observations[5] if backend.core.has_landmark(j))
    assert np.linalg.norm(backend.landmark(j) - xyz[j]) < 0.01


def test_frame_indices_are_mapped_to_backend_numbers():
    poses, xyz, observations = _scene()
    rng = np.random.default_rng(3)
    backend = _bootstrapped(poses, xyz, observations, rng)
    backend.add(_keyframe(2, _perturbed(poses[2], rng), observations[2]))
    assert backend.has_pose(2 * FRAME_STEP)      # frame 14 -> backend keyframe 2
    assert not backend.has_pose(2)              # frame 2 was never a keyframe
    assert backend.core.has_pose(2) and not backend.core.has_pose(3)


def test_refused_keyframe_is_not_mapped():
    poses, xyz, observations = _scene()
    rng = np.random.default_rng(4)
    backend = _bootstrapped(poses, xyz, observations, rng)
    few = dict(list(observations[2].items())[:3])
    with pytest.raises(RuntimeError):
        backend.add(_keyframe(2, poses[2], few))
    assert not backend.has_pose(2 * FRAME_STEP)
    # The next keyframe still gets backend number 2: no gap was left.
    backend.add(_keyframe(3, _perturbed(poses[3], rng), observations[3]))
    assert backend.has_pose(3 * FRAME_STEP) and backend.core.has_pose(2)


def test_reset_starts_a_fresh_backend():
    poses, xyz, observations = _scene()
    backend = _bootstrapped(poses, xyz, observations, np.random.default_rng(5))
    backend.reset()
    assert not backend.initialized
    assert not backend.has_pose(0)


def test_mismatched_arrays_raise_value_error():
    poses, xyz, observations = _scene()
    backend = _bootstrapped(poses, xyz, observations, np.random.default_rng(6))
    with pytest.raises(ValueError):
        backend.core.add_keyframe(2, T0_NS, poses[2].R, poses[2].t,
                                  np.array([1, 2, 3], dtype=np.int64), np.zeros((2, 2)))


@pytest.mark.parametrize("bad", ["nan", "mirror"])
def test_broken_pose_is_refused_at_the_border(bad):
    """bindings.cpp converts poses with toGtsamPose, which runs checkPose: a NaN or
    mirrored rotation from the frontend raises ValueError instead of entering the graph."""
    poses, xyz, observations = _scene()
    backend = _bootstrapped(poses, xyz, observations, np.random.default_rng(8))
    R = poses[2].R.copy()
    if bad == "nan":
        R[0, 0] = np.nan
    else:
        R[:, 0] *= -1                      # det = -1: a mirror, not a rotation
    ids, pixels = _arrays(_keyframe(2, poses[2], observations[2]))
    with pytest.raises(ValueError):
        backend.core.add_keyframe(2, T0_NS, R, poses[2].t, ids, pixels)
    assert backend.core.num_poses() == 2   # nothing was added


def test_pose_guess_follows_the_backend_not_the_drifting_frontend():
    """Lesson 8.5a. The frontend's absolute poses drift away from the backend's map
    (open loop: different scale and position drift). The guess for X(k) must be
    the backend's previous pose moved by the frontend's SHORT motion, which stays
    accurate, rather than the frontend's absolute pose, which does not.

    Here every frontend pose after the bootstrap is shifted by 3 cm more than the
    one before (and its motion is still exact): by keyframe 24 the frontend is
    66 cm off, which made the backend gate out good measurements and fall apart.
    """
    poses, xyz, observations = _scene()
    rng = np.random.default_rng(7)
    backend = _bootstrapped(poses, xyz, observations, rng)
    drift = np.array([0.03, 0.0, 0.01])
    removed = 0
    for k in range(2, KEYFRAMES):
        truth = poses[k]
        drifted = Pose(truth.R, -truth.R @ (truth.center + (k - 1) * drift))  # world -> camera, shifted
        stats = backend.add(_keyframe(k, drifted, observations[k]))
        removed += stats["outliers_removed"]
    assert removed == 0, f"{removed} good measurements gated out"
    for k in range(KEYFRAMES):
        if backend.has_pose(FRAME_STEP * k):
            assert np.linalg.norm(backend.pose(FRAME_STEP * k).center - poses[k].center) < 0.01, f"keyframe {k}"
