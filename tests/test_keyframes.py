"""Keyframe decisions for hovering, moving, turning and noisy cameras."""

import numpy as np
import pytest

from monocular_vio.keyframes import keyframe_reason


def scene(count=100, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.arange(count, dtype=np.int64)
    points = rng.uniform([0, 0], [752, 480], (count, 2)).astype(np.float32)
    reference = {int(i): p.copy() for i, p in zip(ids, points)}
    return reference, ids, points


def test_hovering_camera_never_adds_keyframes():
    reference, ids, points = scene()
    for frames in (2, 50, 500):  # time alone is not a reason
        assert keyframe_reason(reference, ids, points, frames) is None


def test_moving_camera_adds_keyframe_once_shift_is_large_enough():
    reference, ids, points = scene()
    assert keyframe_reason(reference, ids, points + [5, 0], 5) is None
    assert keyframe_reason(reference, ids, points + [20, 0], 5) == "parallax"


def test_fast_turn_that_loses_most_features_adds_keyframe():
    reference, ids, points = scene()
    # Only 30 of 100 reference features survive, barely moved; 70 new ones appear.
    new_ids = np.arange(100, 170, dtype=np.int64)
    new_points = np.full((70, 2), 50, dtype=np.float32)
    current_ids = np.concatenate((ids[:30], new_ids))
    current_points = np.concatenate((points[:30], new_points))
    assert keyframe_reason(reference, current_ids, current_points, 3) == "overlap"


def test_never_two_keyframes_back_to_back():
    reference, ids, points = scene()
    assert keyframe_reason(reference, ids, points + [100, 0], 1) is None
    assert keyframe_reason(reference, ids[:0], points[:0], 1) is None
    assert keyframe_reason(reference, ids, points + [100, 0], 2) == "parallax"


def test_a_few_wild_tracks_do_not_trigger_parallax():
    reference, ids, points = scene()
    noisy = points.copy()
    noisy[:10] += 300  # 10% bad tracks; the median ignores them
    assert keyframe_reason(reference, ids, noisy, 5) is None


def test_empty_reference_means_no_overlap():
    _, ids, points = scene()
    assert keyframe_reason({}, ids, points, 5) == "overlap"


def test_rejects_misaligned_inputs():
    reference, ids, points = scene()
    with pytest.raises(ValueError):
        keyframe_reason(reference, ids, points[:-1], 5)
    with pytest.raises(ValueError):
        keyframe_reason(reference, ids, points, 0)


import cv2  # noqa: E402

from monocular_vio.geometry import project_points  # noqa: E402
from monocular_vio.keyframes import rotation_compensated_shifts  # noqa: E402

K = np.array([[458.0, 0, 376], [0, 458.0, 240], [0, 0, 1]])


def camera_views(R, t, count=120, seed=7):
    """Pixels of one 3D scene seen from the reference camera and a moved camera."""
    rng = np.random.default_rng(seed)
    xyz = rng.uniform([-2, -1.5, 3], [2, 1.5, 6], (count, 3))
    ids = np.arange(count, dtype=np.int64)
    before = project_points(xyz, K).astype(np.float32)
    after = project_points(xyz @ R.T + t, K).astype(np.float32)
    return {int(i): p for i, p in zip(ids, before)}, ids, after


def test_pure_rotation_has_zero_compensated_shift():
    R = cv2.Rodrigues(np.array([0.02, 0.05, -0.01]))[0]  # about 3 degrees
    reference, ids, after = camera_views(R, np.zeros(3))
    before = np.array(list(reference.values()))
    np.testing.assert_allclose(rotation_compensated_shifts(before, after, R, K), 0, atol=1e-3)


def test_turning_on_the_spot_is_not_parallax_once_rotation_is_removed():
    R = cv2.Rodrigues(np.array([0.0, 0.06, 0.0]))[0]  # 3.4 degree yaw: ~27 px of shift
    reference, ids, after = camera_views(R, np.zeros(3))
    assert keyframe_reason(reference, ids, after, 5) == "parallax"  # fooled
    assert keyframe_reason(reference, ids, after, 5, rotation=R, K=K) is None


def test_sideways_motion_while_turning_is_still_parallax():
    R = cv2.Rodrigues(np.array([0.0, 0.06, 0.0]))[0]
    reference, ids, after = camera_views(R, np.array([-0.2, 0, 0]))  # 20 cm sideways
    assert keyframe_reason(reference, ids, after, 5, rotation=R, K=K) == "parallax"
    _, _, small = camera_views(R, np.array([-0.03, 0, 0]))  # 3 cm: not enough
    assert keyframe_reason(reference, ids, small, 5, rotation=R, K=K) is None


def test_rotation_and_k_must_be_given_together():
    reference, ids, points = scene()
    with pytest.raises(ValueError, match="both"):
        keyframe_reason(reference, ids, points, 5, rotation=np.eye(3))
