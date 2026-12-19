"""Closed-form similarity alignment of two corresponding point sets."""

import cv2
import numpy as np
import pytest

from monocular_vio.evaluation import umeyama_alignment


def random_similarity(rng):
    R = cv2.Rodrigues(rng.uniform(-np.pi, np.pi, 3))[0]
    return rng.uniform(0.1, 5.0), R, rng.uniform(-10, 10, 3)


def test_recovers_exact_similarity_transform():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 3))
    s, R, t = random_similarity(rng)
    y = s * x @ R.T + t
    s_hat, R_hat, t_hat = umeyama_alignment(x, y)
    assert np.isclose(s_hat, s)
    np.testing.assert_allclose(R_hat, R, atol=1e-10)
    np.testing.assert_allclose(t_hat, t, atol=1e-10)


def test_noisy_points_give_least_squares_estimate():
    rng = np.random.default_rng(1)
    x = rng.uniform(-5, 5, (500, 3))
    s, R, t = random_similarity(rng)
    y = s * x @ R.T + t + rng.normal(scale=0.01, size=x.shape)
    s_hat, R_hat, t_hat = umeyama_alignment(x, y)
    residual = y - (s_hat * x @ R_hat.T + t_hat)
    # The optimum cannot be worse than the true transform on the same data.
    true_residual = y - (s * x @ R.T + t)
    assert np.sum(residual ** 2) <= np.sum(true_residual ** 2)
    assert abs(s_hat / s - 1) < 1e-3


def test_rigid_mode_keeps_unit_scale():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 3))
    _, R, t = random_similarity(rng)
    s_hat, R_hat, _ = umeyama_alignment(x, 3.0 * x @ R.T + t, with_scale=False)
    assert s_hat == 1.0
    np.testing.assert_allclose(R_hat, R, atol=1e-10)


def test_mirrored_target_still_returns_a_proper_rotation():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 3))
    y = x * [1, 1, -1]  # a reflection: no rotation can produce this exactly
    _, R, _ = umeyama_alignment(x, y)
    assert np.isclose(np.linalg.det(R), 1.0)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)


def test_planar_points_are_enough():
    # Ground vehicles and many drone flights are nearly planar; that is fine.
    rng = np.random.default_rng(4)
    x = np.column_stack((rng.normal(size=(30, 2)), np.zeros(30)))
    s, R, t = random_similarity(rng)
    s_hat, R_hat, _ = umeyama_alignment(x, s * x @ R.T + t)
    np.testing.assert_allclose(R_hat, R, atol=1e-9)


def test_collinear_points_are_rejected():
    x = np.outer(np.linspace(0, 1, 10), [1, 2, 3])
    with pytest.raises(ValueError, match="collinear"):
        umeyama_alignment(x, 2 * x)


from monocular_vio.evaluation import absolute_trajectory_error  # noqa: E402


def test_ate_ignores_frame_and_scale_but_measures_shape_error():
    rng = np.random.default_rng(5)
    truth = np.cumsum(rng.normal(scale=0.1, size=(200, 3)), axis=0)
    s, R, t = random_similarity(rng)
    estimate = (truth @ R) / s - t  # same shape, arbitrary frame and units
    perfect = absolute_trajectory_error(estimate, truth)
    assert perfect.rmse < 1e-9
    assert np.isclose(perfect.scale, s)

    bent = estimate.copy()
    bent[100:] += (bent[100:] - bent[100]) * 0.2  # 20% scale drift halfway
    assert absolute_trajectory_error(bent, truth).rmse > 0.05
    assert np.isclose(perfect.path_length, np.linalg.norm(np.diff(truth, axis=0), axis=1).sum())
