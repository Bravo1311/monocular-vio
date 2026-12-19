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


def keyframe_reason(
    reference: dict[int, np.ndarray],
    ids: np.ndarray,
    points: np.ndarray,
    frames_since_keyframe: int,
    *,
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
    No keyframe is created within min_interval frames of the previous one.
    Overlap is tested first because losing contact is the urgent case.
    """
    if ids.ndim != 1 or points.shape != (len(ids), 2):
        raise ValueError("Expected aligned (N,) IDs and (N, 2) points")
    if frames_since_keyframe < 1:
        raise ValueError("frames_since_keyframe must be at least 1")
    if min_parallax_px <= 0 or not 0 < min_tracked_ratio <= 1 or min_interval < 1:
        raise ValueError("Invalid keyframe thresholds")

    if frames_since_keyframe < min_interval:
        return None
    if not reference:
        return "overlap"

    current = {int(i): p for i, p in zip(ids, points, strict=True)}
    shared = [i for i in reference if i in current]
    if len(shared) < min_tracked_ratio * len(reference):
        return "overlap"

    shifts = [np.linalg.norm(current[i] - reference[i]) for i in shared]
    if np.median(shifts) >= min_parallax_px:
        return "parallax"
    return None
