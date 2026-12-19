"""Synthetic motion tests for the incremental monocular frontend."""

import cv2
import numpy as np

from monocular_vio.geometry import project_points
from monocular_vio.vo import MonocularVO, estimate_pnp


def test_pnp_recovers_world_to_camera_pose_with_outliers():
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-2, -1.5, 4], [2, 1.5, 10], (100, 3))
    K = np.array([[450., 0, 320], [0, 450., 240], [0, 0, 1]])
    R = cv2.Rodrigues(np.array([0.03, -0.07, 0.02]))[0]
    t = np.array([0.6, -0.1, 0.2])
    pixels = project_points(xyz @ R.T + t, K)
    pixels[-20:] = rng.uniform([0, 0], [640, 480], (20, 2))
    pose, keep = estimate_pnp(xyz, pixels, K)
    assert keep[:80].sum() >= 78
    assert keep[80:].sum() <= 2
    np.testing.assert_allclose(pose.R, R, atol=1e-4)
    np.testing.assert_allclose(pose.t, t, atol=1e-3)


def test_vo_bootstrap_replenishment_and_pose_in_common_scale():
    rng = np.random.default_rng(52)
    xyz = rng.uniform([-2, -1.5, 4], [2, 1.5, 8], (150, 3))
    K = np.array([[450., 0, 320], [0, 450., 240], [0, 0, 1]])
    vo = MonocularVO(K)

    def update(indices, camera_x):
        ids = np.asarray(indices, dtype=np.int64)
        points = project_points(xyz[ids] - [camera_x, 0, 0], K).astype(np.float32)
        return vo.update(ids, points)

    assert update(np.arange(100), 0).status == "initializing"
    assert update(np.arange(100), 0).status == "initializing"
    initialized = update(np.arange(150), 0.8)
    assert initialized.status == "tracking"
    np.testing.assert_allclose(initialized.pose.center, [1, 0, 0], atol=0.01)
    third = update(np.arange(150), 1.6)
    assert third.status == "tracking"
    np.testing.assert_allclose(third.pose.center, [2, 0, 0], atol=0.02)
    assert len(vo.landmarks.keys() & set(range(100, 150))) >= 25

    # Drop every original landmark. Only newly triangulated tracks remain.
    fourth = update(np.arange(100, 150), 2.0)
    assert fourth.status == "tracking"
    np.testing.assert_allclose(fourth.pose.center, [2.5, 0, 0], atol=0.03)
    assert update(np.arange(0), 2.4).status == "lost"


def _synthetic_vo(seed, count=150, **kwargs):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform([-2, -1.5, 4], [2, 1.5, 8], (count, 3))
    K = np.array([[450., 0, 320], [0, 450., 240], [0, 0, 1]])
    vo = MonocularVO(K, **kwargs)

    def update(indices, camera_x, shifted=()):
        ids = np.asarray(indices, dtype=np.int64)
        points = project_points(xyz[ids] - [camera_x, 0, 0], K).astype(np.float32)
        for track_id in shifted:
            points[ids == track_id] += 20
        return vo.update(ids, points)

    return vo, update


def test_landmark_survives_until_consecutive_strike_limit():
    vo, update = _synthetic_vo(52, max_strikes=3)
    update(np.arange(100), 0)
    assert update(np.arange(100), 0.8).status == "tracking"
    victim = min(vo.landmarks)

    # Two bad frames: rejected but kept.
    for _ in range(2):
        assert update(np.arange(100), 0.8, shifted=[victim]).status == "tracking"
        assert victim in vo.landmarks
    # One good frame resets the count.
    assert update(np.arange(100), 0.8).status == "tracking"
    for _ in range(2):
        update(np.arange(100), 0.8, shifted=[victim])
    assert victim in vo.landmarks
    # The third consecutive rejection deletes it.
    update(np.arange(100), 0.8, shifted=[victim])
    assert victim not in vo.landmarks


def test_lost_tracking_reinitializes_in_new_segment():
    vo, update = _synthetic_vo(52)
    update(np.arange(100), 0)
    assert update(np.arange(100), 0.8).status == "tracking"
    assert vo.segment == 0

    # Only never-mapped tracks are visible: lost, and the map is cleared.
    lost = update(np.arange(100, 150), 1.0)
    assert lost.status == "lost" and lost.pose is None
    assert vo.landmarks == {} and vo.segment == 1

    # The lost frame is the new bootstrap reference, so one sideways
    # motion is enough to resume in the new world frame.
    resumed = update(np.arange(100, 150), 1.8)
    assert resumed.status == "tracking"
    np.testing.assert_allclose(resumed.pose.center, [1, 0, 0], atol=0.02)
    assert vo.segment == 1


def test_lost_without_features_keeps_initializing():
    vo, update = _synthetic_vo(52)
    update(np.arange(100), 0)
    update(np.arange(100), 0.8)
    assert update(np.arange(0), 1.0).status == "lost"
    assert update(np.arange(0), 1.0).status == "initializing"
    assert update(np.arange(100), 1.0).status == "initializing"
    assert update(np.arange(100), 1.8).status == "tracking"
    assert vo.segment == 1
