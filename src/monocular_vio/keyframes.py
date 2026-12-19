"""Keyframe records and the decision of when to create one."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # avoids a circular import; vo.py will import this module
    from monocular_vio.vo import Pose


@dataclass
class Keyframe:
    """A frame kept for optimization.

    index: frame number in the input sequence.
    timestamp_ns: sensor time, or None for sources without timestamps.
    pose: world-to-camera pose; the optimizer may refine it later.
    observations: every tracked feature in this frame, track ID -> undistorted
        pixel (u, v). Features that are not yet landmarks are kept too,
        because they may be triangulated later and then need this view.
    """

    index: int
    timestamp_ns: int | None
    pose: "Pose"
    observations: dict[int, np.ndarray]


def rotation_compensated_shifts(
    reference_points: np.ndarray,
    current_points: np.ndarray,
    R_current_reference: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Image shift of each feature after removing the camera's rotation.

    For pure rotation, a pixel moves to K @ R @ inv(K) @ [u, v, 1] whatever
    the point's depth. Comparing the actual pixel with that prediction leaves
    only the shift caused by translation, which is what carries depth.

    reference_points, current_points: matching undistorted pixels (N, 2).
    R_current_reference: rotation from the reference camera to the current
        camera (X_current = R @ X_reference + t).
    Returns (N,) distances in pixels. Features whose rotated ray points behind
    the current camera get NaN; they cannot be compared this way.
    """
    rays = np.column_stack((reference_points, np.ones(len(reference_points)))) @ np.linalg.inv(K).T
    rotated = rays @ R_current_reference.T @ K.T
    shifts = np.full(len(reference_points), np.nan)
    ahead = rotated[:, 2] > 1e-9
    predicted = rotated[ahead, :2] / rotated[ahead, 2:3]
    shifts[ahead] = np.linalg.norm(current_points[ahead] - predicted, axis=1)
    return shifts


def keyframe_reason(
    reference: dict[int, np.ndarray],
    ids: np.ndarray,
    points: np.ndarray,
    frames_since_keyframe: int,
    *,
    rotation: np.ndarray | None = None,
    K: np.ndarray | None = None,
    min_parallax_px: float = 15.0,
    min_tracked_ratio: float = 0.5,
    min_interval: int = 2,
) -> str | None:
    """Decide whether the current frame should become a keyframe.

    reference: observations of the latest keyframe (track ID -> pixel).
    ids, points: the current frame's tracked features, aligned (N,) int64
        and (N, 2) float pixels, from the same tracker as the reference.
    frames_since_keyframe: 1 for the frame right after the keyframe.

    Returns the reason as a string, or None to skip this frame:
      "overlap"  - fewer than min_tracked_ratio of the reference features
                   are still tracked, so the chain of shared views would
                   break if we waited longer.
      "parallax" - the median image shift of the shared features is at
                   least min_parallax_px, so the views differ enough to
                   triangulate depth.
    rotation, K: optional rotation from the keyframe camera to the current
        camera, and the camera matrix. When given, the shift is measured
        with rotation removed (see rotation_compensated_shifts), so turning
        on the spot does not count as parallax.
    No keyframe is created within min_interval frames of the previous one.
    Overlap is tested first because losing contact is the urgent case.
    """
    if ids.ndim != 1 or points.shape != (len(ids), 2):
        raise ValueError("Expected aligned (N,) IDs and (N, 2) points")
    if frames_since_keyframe < 1:
        raise ValueError("frames_since_keyframe must be at least 1")
    if min_parallax_px <= 0 or not 0 < min_tracked_ratio <= 1 or min_interval < 1:
        raise ValueError("Invalid keyframe thresholds")
    if (rotation is None) != (K is None):
        raise ValueError("Pass both rotation and K, or neither")

    if frames_since_keyframe < min_interval:
        return None
    if not reference:
        return "overlap"

    current = {int(i): p for i, p in zip(ids, points, strict=True)}
    shared = [i for i in reference if i in current]
    if len(shared) < min_tracked_ratio * len(reference):
        return "overlap"

    reference_points = np.array([reference[i] for i in shared], dtype=np.float64)
    current_points = np.array([current[i] for i in shared], dtype=np.float64)
    if rotation is None:
        shifts = np.linalg.norm(current_points - reference_points, axis=1)
    else:
        shifts = rotation_compensated_shifts(reference_points, current_points, rotation, K)
        shifts = shifts[np.isfinite(shifts)]
    if len(shifts) and np.median(shifts) >= min_parallax_px:
        return "parallax"
    return None
