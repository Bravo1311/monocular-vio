"""Synthetic motion tests for the incremental monocular frontend."""

import cv2
import numpy as np
import pytest

from monocular_vio.geometry import project_points
from monocular_vio.vo import MonocularVO, Pose, estimate_pnp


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


def _synthetic_vo_with_time(seed, count=150, **kwargs):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform([-2, -1.5, 4], [2, 1.5, 8], (count, 3))
    K = np.array([[450., 0, 320], [0, 450., 240], [0, 0, 1]])
    vo = MonocularVO(K, **kwargs)
    calls = iter(range(10_000))

    def update(indices, camera_x, shifted=()):
        ids = np.asarray(indices, dtype=np.int64)
        points = project_points(xyz[ids] - [camera_x, 0, 0], K).astype(np.float32)
        for track_id in shifted:
            points[ids == track_id] += 20
        return vo.update(ids, points, timestamp_ns=next(calls) * 50_000_000)

    return vo, update


def test_bootstrap_views_become_the_first_two_keyframes():
    vo, update = _synthetic_vo_with_time(52)
    update(np.arange(100), 0)
    result = update(np.arange(100), 0.8)
    assert result.keyframe == "bootstrap"
    assert [kf.index for kf in vo.keyframes] == [0, 1]
    assert [kf.timestamp_ns for kf in vo.keyframes] == [0, 50_000_000]
    np.testing.assert_allclose(vo.keyframes[0].pose.center, [0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(vo.keyframes[1].pose.center, [1, 0, 0], atol=0.01)
    assert set(vo.keyframes[0].observations) == set(range(100))


def test_hovering_adds_no_keyframes_and_slow_motion_adds_one_later():
    vo, update = _synthetic_vo_with_time(52)
    update(np.arange(100), 0)
    update(np.arange(100), 0.8)
    for _ in range(20):
        assert update(np.arange(100), 0.8).keyframe is None
    assert len(vo.keyframes) == 2

    reasons = [update(np.arange(100), 0.8 + 0.04 * step).keyframe for step in range(1, 15)]
    first = next(i for i, reason in enumerate(reasons) if reason is not None)
    assert reasons[first] == "parallax"
    assert first >= 2  # a few small steps are not enough on their own
    # Frames 0-1 bootstrap and 2-21 hover, so step 1 is frame 22.
    assert vo.keyframes[2].index == 22 + first
    assert set(reasons) <= {None, "parallax"}  # never "overlap": all tracks survive


def test_keyframe_omits_observations_rejected_by_pnp():
    vo, update = _synthetic_vo_with_time(52)
    update(np.arange(100), 0)
    update(np.arange(100), 0.8)
    victim = min(vo.landmarks)
    update(np.arange(100), 0.8)  # not right after the bootstrap keyframe
    result = update(np.arange(100), 1.4, shifted=[victim])
    assert result.keyframe == "parallax"
    assert victim not in vo.keyframes[-1].observations
    assert victim in vo.landmarks  # one strike only; still in the map


def test_losing_tracking_clears_the_keyframes_of_that_segment():
    vo, update = _synthetic_vo_with_time(52)
    update(np.arange(100), 0)
    update(np.arange(100), 0.8)
    assert update(np.arange(100, 150), 1.0).status == "lost"
    assert vo.keyframes == []
    assert update(np.arange(100, 150), 1.8).keyframe == "bootstrap"
    assert [kf.index for kf in vo.keyframes] == [2, 3]


def _world_change(R_w, t_w):
    """A rigid change of world frame, x_new = R_w @ x_old + t_w, applied to poses and points."""
    def pose(p):                       # world -> camera, re-expressed in the new world
        R = p.R @ R_w.T
        return type(p)(R, p.t - R @ t_w)

    def point(x):
        return R_w @ x + t_w

    return pose, point


def test_apply_correction_moves_the_whole_frontend_into_the_backend_frame():
    """Lesson 8.5b. The backend says the current keyframe is at `corrected`, in its
    own frame. Every pose and point the frontend keeps moves by the same correction,
    except landmarks the backend sent, which are taken as given."""
    vo, update = _synthetic_vo_with_time(52)
    update(np.arange(100), 0)
    assert update(np.arange(150), 0.8).keyframe == "bootstrap"   # tracks 100-149 wait in anchors
    assert vo._anchors

    move_pose, move_point = _world_change(cv2.Rodrigues(np.array([0.0, 0.17, 0.05]))[0],
                                          np.array([0.3, -0.1, 0.2]))
    corrected = move_pose(vo.pose)
    landmarks_before = dict(vo.landmarks)
    keyframes_before = [kf.pose for kf in vo.keyframes]
    anchors_before = [anchor.pose for anchor in vo._anchors]
    sent_id = min(vo.landmarks)
    sent = move_point(vo.landmarks[sent_id]) + [0.05, 0.0, 0.0]   # the backend's (better) value

    vo.apply_correction(corrected, {sent_id: sent})

    np.testing.assert_allclose(vo.pose.R, corrected.R, atol=1e-12)
    np.testing.assert_allclose(vo.pose.t, corrected.t, atol=1e-12)
    np.testing.assert_allclose(vo.landmarks[sent_id], sent, atol=1e-12)
    assert vo.landmarks.keys() == landmarks_before.keys()
    for track_id, xyz in landmarks_before.items():
        if track_id != sent_id:
            np.testing.assert_allclose(vo.landmarks[track_id], move_point(xyz), atol=1e-9)
    for kf, before in zip(vo.keyframes, keyframes_before, strict=True):
        np.testing.assert_allclose(kf.pose.R, move_pose(before).R, atol=1e-9)
        np.testing.assert_allclose(kf.pose.t, move_pose(before).t, atol=1e-9)
    for anchor, before in zip(vo._anchors, anchors_before, strict=True):
        np.testing.assert_allclose(anchor.pose.t, move_pose(before).t, atol=1e-9)

    # Tracking goes on in the corrected frame: the camera at x = 1.2 is at 1.5 old
    # units (bootstrap scale 0.8 -> 1), i.e. move_point([1.5, 0, 0]) in the new frame,
    # and new landmarks are triangulated from the corrected anchors.
    result = update(np.arange(150), 1.2)
    assert result.status == "tracking"
    np.testing.assert_allclose(result.pose.center, move_point(np.array([1.5, 0.0, 0.0])), atol=0.02)
    new_ids = set(range(100, 150)) & vo.landmarks.keys()
    assert len(new_ids) >= 25
    xyz = vo.landmarks[min(new_ids)]
    truth = move_point(1.25 * _synthetic_xyz(52)[min(new_ids)])     # same scene, old units -> new frame
    np.testing.assert_allclose(xyz, truth, atol=0.05)


def test_apply_correction_needs_a_tracking_frontend():
    vo, update = _synthetic_vo_with_time(52)
    update(np.arange(100), 0)                    # still initializing: no pose, no map
    with pytest.raises(RuntimeError):
        vo.apply_correction(Pose(np.eye(3), np.zeros(3)), {})


def _synthetic_xyz(seed, count=150):
    """The landmark positions _synthetic_vo_with_time(seed) uses, in metres."""
    rng = np.random.default_rng(seed)
    return rng.uniform([-2, -1.5, 4], [2, 1.5, 8], (count, 3))
