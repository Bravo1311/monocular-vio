"""Tests for associating observations across two camera frames."""

import cv2
import numpy as np
import pytest

from monocular_vio.geometry import (
    estimate_essential_matrix, match_observations, recover_relative_pose,
    triangulate_two_view, triangulation_parallax_deg, project_points,
    two_view_reprojection_errors, landmark_quality_mask,
)


def test_matches_shuffled_ids_and_drops_nonshared_observations():
    ids0 = np.array([4, 9, 2], dtype=np.int64)
    points0 = np.array([[40, 41], [90, 91], [20, 21]], dtype=np.float32)
    ids1 = np.array([2, 10, 4], dtype=np.int64)
    points1 = np.array([[23, 24], [100, 101], [43, 44]], dtype=np.float32)
    common, matched0, matched1 = match_observations(ids0, points0, ids1, points1)

    np.testing.assert_array_equal(common, [2, 4])
    np.testing.assert_array_equal(matched0, [[20, 21], [40, 41]])
    np.testing.assert_array_equal(matched1, [[23, 24], [43, 44]])
    assert common.dtype == np.int64
    assert matched0.dtype == matched1.dtype == np.float32


@pytest.mark.parametrize("ids1", [
    np.array([], dtype=np.int64),
    np.array([4, 5], dtype=np.int64),
])
def test_no_shared_ids_preserves_empty_shapes(ids1):
    ids0 = np.array([0, 1], dtype=np.int64)
    points0 = np.zeros((2, 2), dtype=np.float32)
    points1 = np.zeros((len(ids1), 2), dtype=np.float32)
    common, matched0, matched1 = match_observations(ids0, points0, ids1, points1)

    assert common.shape == (0,)
    assert matched0.shape == matched1.shape == (0, 2)


def test_duplicate_ids_are_rejected():
    ids = np.array([3, 3], dtype=np.int64)
    points = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="unique"):
        match_observations(ids, points, ids, points)


@pytest.fixture
def synthetic_views():
    """Generate image observations with known motion and 20 false matches."""
    rng = np.random.default_rng(42)
    K = np.array([[458.654, 0, 367.215], [0, 457.296, 248.375], [0, 0, 1.0]])
    X0 = rng.uniform([-2, -1.5, 4], [2, 1.5, 10], (120, 3))
    R, _ = cv2.Rodrigues(np.array([0.03, -0.07, 0.02]))
    t = np.array([0.65, -0.1, 0.2])
    X1 = X0 @ R.T + t

    def project(X):
        pixels = X @ K.T
        return pixels[:, :2] / pixels[:, 2:]

    p0, p1 = project(X0), project(X1)
    p0 += rng.normal(0, 0.08, p0.shape)
    p1 += rng.normal(0, 0.08, p1.shape)
    p1[-20:] = rng.uniform([0, 0], [752, 480], (20, 2))

    # Used only as a test oracle, not as estimator input.
    tx, ty, tz = t
    E_true = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]]) @ R
    return p0, p1, K, E_true


def test_essential_matrix_agrees_with_known_motion_and_rejects_outliers(synthetic_views):
    p0, p1, K, E_true = synthetic_views
    cv2.setRNGSeed(42)

    E, keep = estimate_essential_matrix(p0, p1, K)

    assert E.shape == (3, 3)
    assert keep.shape == (120,)
    assert keep.dtype == np.bool_
    assert int(keep[:100].sum()) >= 90
    assert int(keep[100:].sum()) <= 3
    # E has an arbitrary nonzero scale and sign. Compare normalized matrices.
    agreement = abs(np.sum(E * E_true)) / (np.linalg.norm(E) * np.linalg.norm(E_true))
    assert agreement > 0.98
    singular_values = np.linalg.svd(E, compute_uv=False)
    assert singular_values[2] < singular_values[0] * 1e-6
    np.testing.assert_allclose(singular_values[0], singular_values[1], rtol=1e-6)


def test_essential_matrix_rejects_too_few_points(synthetic_views):
    p0, p1, K, _ = synthetic_views
    with pytest.raises(ValueError, match="eight"):
        estimate_essential_matrix(p0[:4], p1[:4], K)


def test_essential_matrix_rejects_failed_solver(synthetic_views, monkeypatch):
    p0, p1, K, _ = synthetic_views
    monkeypatch.setattr(cv2, "findEssentialMat", lambda *args, **kwargs: (None, None))
    with pytest.raises(RuntimeError, match="single matrix"):
        estimate_essential_matrix(p0, p1, K)


def test_recover_pose_from_estimated_essential_matrix(synthetic_views):
    p0, p1, K, _ = synthetic_views
    cv2.setRNGSeed(42)
    E, keep = estimate_essential_matrix(p0, p1, K)
    original_keep = keep.copy()
    R, t, pose_keep = recover_relative_pose(E, p0, p1, K, keep)

    # Synthetic motion is an independent test oracle.
    expected_R, _ = cv2.Rodrigues(np.array([0.03, -0.07, 0.02]))
    expected_t = np.array([0.65, -0.1, 0.2])
    expected_t /= np.linalg.norm(expected_t)
    rotation_error = np.arccos(np.clip((np.trace(R @ expected_R.T) - 1) / 2, -1, 1))
    assert rotation_error < np.deg2rad(2)
    assert np.dot(t, expected_t) > 0.98
    assert t.shape == (3,)
    np.testing.assert_allclose(np.linalg.norm(t), 1.0, atol=1e-8)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-8)
    assert pose_keep.dtype == np.bool_
    assert pose_keep.shape == keep.shape
    assert np.all(~pose_keep | keep)
    assert pose_keep[:100].sum() >= 90
    np.testing.assert_array_equal(keep, original_keep)


def test_recover_pose_rejects_insufficient_ransac_inliers(synthetic_views):
    p0, p1, K, E = synthetic_views
    keep = np.zeros(len(p0), dtype=bool)
    with pytest.raises(ValueError, match="five RANSAC"):
        recover_relative_pose(E, p0, p1, K, keep)


def test_recover_pose_rejects_unsuccessful_cheirality_check(synthetic_views, monkeypatch):
    p0, p1, K, E = synthetic_views
    keep = np.ones(len(p0), dtype=bool)
    monkeypatch.setattr(cv2, "recoverPose", lambda *args, **kwargs: (
        0, np.eye(3), np.array([[1.0], [0.0], [0.0]]),
        np.zeros((len(p0), 1), dtype=np.uint8),
    ))
    with pytest.raises(RuntimeError, match="cheirality"):
        recover_relative_pose(E, p0, p1, K, keep)


def test_triangulates_known_points_in_camera_zero_frame():
    K = np.array([[458.654, 0, 367.215], [0, 457.296, 248.375], [0, 0, 1.0]])
    R, _ = cv2.Rodrigues(np.array([0.03, -0.07, 0.02]))
    t = np.array([0.65, -0.1, 0.2])
    expected = np.array([[1.0, 0.2, 4.0], [-0.5, 1.0, 6.0], [0.2, -0.8, 8.0]])

    def project(xyz):
        h = xyz @ K.T
        return h[:, :2] / h[:, 2:]

    p0 = project(expected)
    p1 = project(expected @ R.T + t)
    xyz, valid = triangulate_two_view(p0, p1, K, R, t)

    assert xyz.shape == (3, 3)
    assert xyz.dtype == np.float64
    assert valid.dtype == np.bool_
    assert valid.all()
    np.testing.assert_allclose(xyz, expected, atol=1e-8, rtol=0)


def test_triangulation_rejects_negative_depth_and_points_at_infinity():
    K = np.eye(3)
    R = np.eye(3)
    t = np.array([1.0, 0.0, 0.0])
    # Positive depth, negative depth, then equal rays at infinity.
    p0 = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    p1 = np.array([[0.2, 0.0], [-0.2, 0.0], [0.0, 0.0]])
    xyz, valid = triangulate_two_view(p0, p1, K, R, t)
    assert xyz.shape == (3, 3)
    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_allclose(xyz[0], [0, 0, 5], atol=1e-8)
    assert np.isnan(xyz[2]).all()


def test_triangulation_empty_input_preserves_shapes():
    points = np.empty((0, 2), dtype=np.float32)
    xyz, valid = triangulate_two_view(points, points, np.eye(3), np.eye(3), np.array([1., 0., 0.]))
    assert xyz.shape == (0, 3)
    assert valid.shape == (0,)


def test_parallax_uses_camera_centers_in_same_frame():
    R, _ = cv2.Rodrigues(np.array([0.0, 0.4, 0.0]))
    center = np.array([2.0, 0.0, 0.0])
    t = -R @ center
    xyz = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1000.0]])
    angles = triangulation_parallax_deg(xyz, R, t)
    assert angles.shape == (2,)
    np.testing.assert_allclose(angles[0], 90.0, atol=1e-8)
    np.testing.assert_allclose(angles[1], np.degrees(2 * np.arctan(0.001)), atol=1e-8)
    np.testing.assert_allclose(triangulation_parallax_deg(xyz * 4, R, t * 4), angles, atol=1e-8)


def test_parallax_marks_undefined_rays_without_reordering():
    xyz = np.array([[0, 0, 0], [1, 0, 1], [2, 0, 0], [np.nan, 0, 0]])
    angles = triangulation_parallax_deg(xyz, np.eye(3), np.array([-2., 0, 0]))
    assert np.isnan(angles[[0, 2, 3]]).all()
    np.testing.assert_allclose(angles[1], 90.0, atol=1e-8)


def test_empty_parallax_returns_empty_vector():
    angles = triangulation_parallax_deg(np.empty((0, 3)), np.eye(3), np.array([-1., 0, 0]))
    assert angles.shape == (0,)


def test_project_points_uses_pinhole_projection():
    K = np.array([[400., 0, 320.], [0, 500., 240.], [0, 0, 1.]])
    xyz = np.array([[0, 0, 4], [1, -2, 5], [-2, 1, 4]], dtype=np.float64)
    pixels = project_points(xyz, K)
    np.testing.assert_allclose(pixels, [[320, 240], [400, 40], [120, 365]], atol=1e-10)
    assert pixels.shape == (3, 2)
    assert pixels.dtype == np.float64


def test_project_points_preserves_invalid_rows():
    xyz = np.array([[0., 0., 0.], [1., 2., 4.], [0., 0., -1.], [np.nan, 0., 2.]])
    pixels = project_points(xyz, np.eye(3))
    assert np.isnan(pixels[[0, 2, 3]]).all()
    np.testing.assert_allclose(pixels[1], [0.25, 0.5])


def test_project_empty_points():
    assert project_points(np.empty((0, 3)), np.eye(3)).shape == (0, 2)


def test_reprojection_error_uses_two_camera_frames():
    K = np.array([[100., 0, 20.], [0, 200., 30.], [0, 0, 1.]])
    R = np.array([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
    t = np.array([1., 0., 1.])
    xyz = np.array([[1., 0, 2]])
    # Camera 0 predicts (70,30), camera 1 predicts (20+100/3,30+200/3).
    p0 = np.array([[73., 34.]])
    p1 = np.array([[20 + 100/3 - 6, 30 + 200/3 + 8]])
    e0, e1 = two_view_reprojection_errors(xyz, p0, p1, K, R, t)
    assert e0.shape == e1.shape == (1,)
    np.testing.assert_allclose(e0, [5.], atol=1e-10)
    np.testing.assert_allclose(e1, [10.], atol=1e-10)


def test_reprojection_error_marks_invalid_depth_as_infinity():
    xyz = np.array([[0., 0., 1.], [0., 0., 3.], [np.nan, 0., 1.]])
    pixels = np.zeros((3, 2))
    e0, e1 = two_view_reprojection_errors(
        xyz, pixels, pixels, np.eye(3), np.eye(3), np.array([0., 0., -2.])
    )
    np.testing.assert_array_equal(e0, [0., 0., np.inf])
    np.testing.assert_array_equal(e1, [np.inf, 0., np.inf])


def test_landmark_quality_requires_all_checks_and_accepts_threshold_boundary():
    depth = np.array([True, False, True, True, True, True, True, True, True, True])
    angles = np.array([2., 4, 1, 4, 4, np.nan, 4, np.inf, 4, 181])
    e0 = np.array([1., 0, 0, 2, 0, 0, np.inf, 0, -1, 0])
    e1 = np.array([1., 0, 0, 0, 2, 0, 0, 0, 0, 0])
    keep = landmark_quality_mask(depth, angles, e0, e1)
    np.testing.assert_array_equal(keep, [True] + [False] * 9)
    assert keep.dtype == np.bool_


def test_landmark_quality_respects_custom_thresholds():
    depth = np.array([True, True])
    angles = np.array([1., 3.])
    errors = np.array([0.5, 1.5])
    keep = landmark_quality_mask(
        depth, angles, errors, errors, min_parallax_deg=1., max_error_px=2.
    )
    np.testing.assert_array_equal(keep, [True, True])


def test_landmark_quality_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="matching shapes"):
        landmark_quality_mask(np.ones(2, dtype=bool), np.ones(3), np.zeros(2), np.zeros(2))
