"""Two-view geometry using undistorted pixel observations."""

import cv2
import numpy as np


def match_observations(
    ids0: np.ndarray,
    points0: np.ndarray,
    ids1: np.ndarray,
    points1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Associate two frames by persistent track ID from the same tracker.

    Each frame supplies unique int64 IDs shaped (N,) and finite float32
    pixel positions shaped (N, 2). The two frames can have different sizes
    and different row order.

    Return (common_ids, matched0, matched1), ordered by ascending common ID.
    Each row in matched0 corresponds to the same track as that row in
    matched1. Empty intersections return shapes (0,), (0, 2), and (0, 2).
    These are candidate correspondences for geometric verification.
    """
    for ids, points in ((ids0, points0), (ids1, points1)):
        if ids.ndim != 1 or ids.dtype != np.int64:
            raise ValueError("Expected one-dimensional int64 IDs")
        if points.shape != (len(ids), 2) or points.dtype != np.float32:
            raise ValueError("Expected one float32 (u, v) position per ID")
        if not np.isfinite(points).all():
            raise ValueError("Point coordinates must be finite")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Track IDs must be unique within each frame")

    # 2. Find shared IDs
    common_ids, indices0, indices1 = np.intersect1d(
        ids0, ids1, return_indices=True
    )
    
    # 3. Extract matching coordinates
    matched0 = points0[indices0]
    matched1 = points1[indices1]
    
    return common_ids, matched0, matched1


def estimate_essential_matrix(
    points0: np.ndarray,
    points1: np.ndarray,
    K: np.ndarray,
    *,
    threshold_px: float = 1.0,
    confidence: float = 0.999,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate E and return an aligned Boolean RANSAC inlier mask.

    points0 and points1 are corresponding undistorted pixel coordinates;
    both arrays have shape (N, 2) and use the same zero-skew camera matrix K.
    Require at least eight pairs for this wrapper, although the OpenCV
    solver uses five points per minimal hypothesis.

    The convention is X1 = R10 @ X0 + t10, E = [t10]_x @ R10.
    Normalized homogeneous rays satisfy x1.T @ E @ x0 = 0.
    E is defined up to scale, and only candidate inliers are returned.

    Raises ValueError for invalid inputs and RuntimeError if a single
    usable essential matrix with at least five inliers is unavailable.
    """
    for points in (points0, points1):
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Expected points shaped (N, 2)")
        if points.dtype not in (np.float32, np.float64) or not np.isfinite(points).all():
            raise ValueError("Expected finite floating-point coordinates")
    if points0.shape != points1.shape:
        raise ValueError("Point arrays must have the same shape")
    if len(points0) < 8:
        raise ValueError("At least eight matched points are required")
    if (
        K.shape != (3, 3) or not np.isfinite(K).all()
        or K[0, 0] <= 0 or K[1, 1] <= 0
        or not np.array_equal(K[2], [0, 0, 1])
        or K[0, 1] != 0 or K[1, 0] != 0
    ):
        raise ValueError("Expected a valid zero-skew camera matrix K")
    if not np.isfinite(threshold_px) or threshold_px <= 0:
        raise ValueError("threshold_px must be finite and positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")

    E, mask = cv2.findEssentialMat(
        points0,
        points1,
        cameraMatrix=K,
        method=cv2.RANSAC,
        prob=confidence,
        threshold=threshold_px,
    )

    if E is None or mask is None or E.shape != (3, 3):
        raise RuntimeError("Essential matrix estimation did not return a single matrix")
    if not np.isfinite(E).all() or np.linalg.norm(E) == 0:
        raise RuntimeError("Essential matrix estimation returned an invalid matrix")
    inliers = mask.reshape(-1).astype(bool)
    if inliers.shape != (len(points0),) or inliers.sum() < 5:
        raise RuntimeError("Essential matrix estimation has insufficient inliers")
    return E, inliers
