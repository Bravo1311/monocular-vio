"""Frontend-side wrapper around the C++ backend (lesson 8.4).

Speaks the frontend's language: ``Keyframe`` objects, world-to-camera ``Pose``,
frame indices and nanosecond timestamps. The C++ module ``gtsam_vio_py`` does
the convention conversions; this wrapper only keeps the bookkeeping:

- Backend keyframe numbers are 0, 1, 2, ... (``initialize`` creates X(0) and
  X(1)), while ``Keyframe.index`` is the frame number in the sequence (e.g. 0,
  7, 15, ...). ``_k_of_frame`` maps one to the other.
- The first two keyframes of a segment are the bootstrap pair: they are held
  until both are there, then go to ``initialize`` together with the
  frontend's bootstrap landmarks.
- A new tracking segment has a new world frame and scale: ``reset()`` starts a
  fresh backend.

The module is built by colcon (package gtsam_vio). Outside the Docker image it
is not importable, which is why it is imported lazily.
"""

from __future__ import annotations

import numpy as np

from monocular_vio.keyframes import Keyframe
from monocular_vio.vo import Pose


def _arrays(keyframe: Keyframe) -> tuple[np.ndarray, np.ndarray]:
    """A keyframe's observations as aligned (N,) int64 ids and (N, 2) float64 pixels."""
    ids = np.fromiter(keyframe.observations, dtype=np.int64, count=len(keyframe.observations))
    pixels = np.array([keyframe.observations[i] for i in ids], dtype=np.float64).reshape(-1, 2)
    return ids, pixels


class Backend:
    """One C++ VioCore per tracking segment, fed with frontend keyframes."""

    def __init__(self, K: np.ndarray, *, lag_s: float = 4.0) -> None:
        import gtsam_vio_py  # built by colcon; only available inside the Docker image

        self._module = gtsam_vio_py
        self.K = np.asarray(K, dtype=np.float64).copy()
        self.lag_s = lag_s
        self.reset()

    def reset(self) -> None:
        """Forget everything: call when the frontend starts a new segment."""
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        self.core = self._module.VioCore(fx, fy, cx, cy, lag_s=self.lag_s)
        self._k_of_frame: dict[int, int] = {}
        self._first: Keyframe | None = None
        self._previous: Keyframe | None = None

    @property
    def initialized(self) -> bool:
        return self._first is None and bool(self._k_of_frame)

    def add(self, keyframe: Keyframe,
            landmarks: dict[int, np.ndarray] | None = None) -> dict[str, int] | None:
        """Feed one frontend keyframe; returns the backend's stats, or None while bootstrapping.

        landmarks: the frontend's bootstrap landmarks (track id -> world xyz),
            required with the SECOND keyframe of a segment, ignored afterwards.

        Raises RuntimeError (from C++) if a keyframe sees too few known landmarks;
        the keyframe is then not added.
        """
        # Case 1: first keyframe of the segment -> wait for the second
        if self._first is None and not self._k_of_frame:
            self._first = keyframe
            return None

        # Case 2: second keyframe -> the bootstrap pair goes to initialize()
        if self._first is not None:
            first, second = self._first, keyframe
            ids0, pixels0 = _arrays(first)
            ids1, pixels1 = _arrays(second)
            landmark_ids = np.fromiter(landmarks, dtype=np.int64, count=len(landmarks))
            landmark_xyz = np.array([landmarks[i] for i in landmark_ids], dtype=np.float64).reshape(-1, 3)
            self.core.initialize(first.timestamp_ns, first.pose.R, first.pose.t, ids0, pixels0,
                                 second.timestamp_ns, second.pose.R, second.pose.t, ids1, pixels1,
                                 landmark_ids, landmark_xyz)
            self._k_of_frame = {first.index: 0, second.index: 1}
            self._first = None
            self._previous = second
            return None

        # Case 3: every later keyframe -> the next backend number
        k = len(self._k_of_frame)
        ids, pixels = _arrays(keyframe)
        motion = keyframe.pose.relative_to(self._previous.pose)   # frontend's step
        anchor = self.pose(self._previous.index)
        R_new = motion.R @ anchor.R
        t_new = motion.R @ anchor.t + motion.t
        stats = self.core.add_keyframe(k, keyframe.timestamp_ns, R_new, t_new, ids, pixels)
        self._k_of_frame[keyframe.index] = k   # only reached if add_keyframe did not raise
        self._previous = keyframe
        return stats

    def has_pose(self, frame_index: int) -> bool:
        """True if the keyframe of this frame is still in the backend's window."""
        k = self._k_of_frame.get(frame_index)
        return k is not None and self.core.has_pose(k)

    def pose(self, frame_index: int) -> Pose:
        """Optimized world-to-camera pose of the keyframe of this frame."""
        R, t = self.core.pose(self._k_of_frame[frame_index])
        return Pose(np.asarray(R), np.asarray(t))

    def landmark(self, track_id: int) -> np.ndarray:
        """Optimized world position of a landmark."""
        return np.asarray(self.core.landmark(track_id))
