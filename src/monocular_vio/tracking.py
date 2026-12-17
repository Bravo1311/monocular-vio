"""Sparse optical flow between two images, without persistent track state."""

from numbers import Real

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


def _points_in_image(points: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Return a mask for finite points within a grayscale image's bounds."""
    height, width = image_shape
    return (
        np.isfinite(points).all(axis=1)
        & (points[:, 0] >= 0) & (points[:, 0] < width)
        & (points[:, 1] >= 0) & (points[:, 1] < height)
    )


def track_lk_forward_backward(
    previous_image: np.ndarray,
    next_image: np.ndarray,
    previous_points: np.ndarray,
    *,
    fb_threshold: float = 1.0,
    window_size: tuple[int, int] = (21, 21),
    max_level: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track forward and reject tracks with an inconsistent return position.

    Inputs follow track_lk's image and point contracts. fb_threshold is a
    finite nonnegative number of pixels in the undistorted image grid.

    Returns:
        forward_points: float32 (N, 2) candidates in original input row order.
        keep: Boolean (N,) mask, requiring both LK passes, in-image finite
            coordinates, and round-trip error <= fb_threshold.
        fb_error: float32 (N,) round-trip distances in pixels. Failed or
            unevaluated rows contain infinity, not a misleading zero.

    Backward LK runs only on eligible forward tracks. The returned arrays
    retain all N original rows, even when only a subset survives. This is a
    consistency filter, not proof that a correspondence is physically correct.
    """
    if (
        isinstance(fb_threshold, bool)
        or not isinstance(fb_threshold, Real)
        or not np.isfinite(fb_threshold)
        or fb_threshold < 0
    ):
        raise ValueError("fb_threshold must be a finite nonnegative number of pixels")

    forward_points, forward_status = track_lk(
        previous_image, next_image, previous_points,
        window_size=window_size, max_level=max_level,
    )
    count = len(previous_points)
    keep = np.zeros(count, dtype=bool)
    fb_error = np.full(count, np.inf, dtype=np.float32)
    eligible = (
        forward_status
        & _points_in_image(previous_points, previous_image.shape)
        & _points_in_image(forward_points, next_image.shape)
    )
    # Example: eligible=[True, False, True] gives original row indices [0, 2].
    forward_indices = np.flatnonzero(eligible)
    if len(forward_indices) == 0:
        return forward_points, keep, fb_error

    backward_points, backward_status = track_lk(
        next_image, previous_image, forward_points[forward_indices],
        window_size=window_size, max_level=max_level,
    )
    backward_valid = backward_status & _points_in_image(backward_points, previous_image.shape)
    valid_indices = forward_indices[backward_valid]
    if len(valid_indices) == 0:
        return forward_points, keep, fb_error

    # These two (M, 2) arrays now refer to the same M original tracks.
    original_points = previous_points[valid_indices]
    returned_points = backward_points[backward_valid]

    round_trip_errors = np.linalg.norm(returned_points - original_points, axis = 1)
    fb_error[valid_indices] = round_trip_errors
    keep[valid_indices] = round_trip_errors <= fb_threshold

    return forward_points, keep, fb_error


def propagate_track_ids(
    previous_ids: np.ndarray,
    forward_points: np.ndarray,
    keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Carry the IDs of surviving tracks into the next frame.

    Inputs share the same N rows: previous_ids is an int64 vector,
    forward_points is a float32 (N, 2) array of next-frame (u, v) positions,
    and keep is the Boolean mask from track_lk_forward_backward.

    Return (next_ids, next_points) in input order, with shapes (M,) and
    (M, 2), where M is the number of true entries in keep.
    """
    if previous_ids.ndim != 1 or previous_ids.dtype != np.int64:
        raise ValueError("Expected a one-dimensional int64 ID array")
    count = len(previous_ids)
    if forward_points.shape != (count, 2) or forward_points.dtype != np.float32:
        raise ValueError("Expected one float32 (u, v) position per ID")
    if keep.shape != (count,) or keep.dtype != np.bool_:
        raise ValueError("Expected one Boolean keep decision per ID")

    next_ids = previous_ids[keep]
    next_points = forward_points[keep]
    return next_ids, next_points


def allocate_track_ids(
    count: int, next_id: int,
) -> tuple[np.ndarray, int]:
    """Allocate count consecutive int64 IDs and return the next unused ID.

    The caller starts next_id at zero for a new sequence and carries the
    returned counter across frames. Dropping features never resets it.
    """
    if type(count) is not int or count < 0:
        raise ValueError("count must be a nonnegative Python integer")
    if type(next_id) is not int or next_id < 0:
        raise ValueError("next_id must be a nonnegative Python integer")
    if next_id + count > 2**63:
        raise OverflowError("Feature IDs exceed the int64 range")
    if count == 0:
        return np.empty(0, dtype=np.int64), next_id

    offsets = np.arange(count, dtype=np.int64)
    new_ids = offsets + next_id
    return new_ids, next_id + count