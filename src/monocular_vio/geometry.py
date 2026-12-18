"""Two-view geometry using undistorted pixel observations."""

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
    
    
