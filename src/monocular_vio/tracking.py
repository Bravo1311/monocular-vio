"""Sparse optical flow between two images, without persistent track state."""

import cv2
import numpy as np


def track_lk(
    previous_image: np.ndarray,
    next_image: np.ndarray,
    previous_points: np.ndarray,
    *,
    window_size: tuple[int, int] = (21, 21),
    max_level: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate one forward LK displacement for each input point.

    Inputs are equal-size nonempty 2D uint8 grayscale images and finite
    float32 points shaped (N, 2), with each row in (u, v) pixel order.
    Both images must use the same pixel model; the lesson uses undistorted
    images with unchanged K.

    Returns:
        next_points: float32 array shaped (N, 2), retaining input row order.
        success: Boolean array shaped (N,), from OpenCV's LK status flags.
        Rows with success=False must not be used as measurements. A true
        status is solver success, not geometric verification of a match.

    Empty input points return arrays shaped (0, 2) and (0,). This operation
    does not filter or reorder rows, assign IDs, or perform a backward pass.
    """
    for name, image in (("previous_image", previous_image), ("next_image", next_image)):
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 2
            or image.dtype != np.uint8
            or image.size == 0
        ):
            raise ValueError(f"{name} must be a nonempty 2D uint8 grayscale image")
    if previous_image.shape != next_image.shape:
        raise ValueError("Images must have the same shape")
    if (
        not isinstance(previous_points, np.ndarray)
        or previous_points.ndim != 2
        or previous_points.shape[1] != 2
        or previous_points.dtype != np.float32
    ):
        raise ValueError("Expected float32 points shaped (N, 2)")
    if not np.isfinite(previous_points).all():
        raise ValueError("Previous points must contain only finite coordinates")
    if len(previous_points) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=bool)

    # OpenCV expects contiguous float32 coordinates; its usual point layout is (N, 1, 2).
    lk_points = np.ascontiguousarray(previous_points.reshape(-1, 1, 2))
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)

    # YOUR IMPLEMENTATION:
    # 1. Call cv2.calcOpticalFlowPyrLK with the two images, lk_points, and None
    #    for nextPts. Use named winSize=window_size, maxLevel=max_level, criteria=criteria.
    # 2. Unpack nextPts, status, err. The err output is unused in this component.
    # 3. Return nextPts as float32 (N, 2) and status as Boolean (N,).
    # Keep every row so output row i corresponds to previous_points[i].
    
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_image,
        next_image,
        lk_points,
        None,
        winSize=window_size,
        maxLevel=max_level,
        criteria=criteria,
    )

    next_points = next_points.reshape(-1, 2)
    success = status.reshape(-1).astype(bool)
    
    return next_points, success
