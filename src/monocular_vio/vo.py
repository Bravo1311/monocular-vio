"""Incremental monocular VO using tracked IDs and a small active landmark map."""

from dataclasses import dataclass

import cv2
import numpy as np

from monocular_vio.geometry import (
    estimate_essential_matrix,
    landmark_quality_mask,
    match_observations,
    project_points,
    recover_relative_pose,
    triangulate_two_view,
    triangulation_parallax_deg,
    two_view_reprojection_errors,
)
from monocular_vio.keyframes import Keyframe, keyframe_reason


@dataclass(frozen=True)
class Pose:
    """World-to-camera transform: Xc = R @ Xw + t."""

    R: np.ndarray
    t: np.ndarray

    @property
    def center(self) -> np.ndarray:
        """Camera center in world coordinates."""
        return -self.R.T @ self.t

    def relative_to(self, reference: "Pose") -> "Pose":
        """Transform points from the reference camera into this camera."""
        rotation = self.R @ reference.R.T
        return Pose(rotation, self.t - rotation @ reference.t)


def estimate_pnp(
    xyz: np.ndarray, pixels: np.ndarray, K: np.ndarray,
    *, min_inliers: int = 12, threshold_px: float = 3.0,
) -> tuple[Pose, np.ndarray]:
    """Estimate world-to-camera pose by PnP RANSAC and pose-only refinement."""
    if xyz.shape != (len(pixels), 3) or pixels.shape != (len(xyz), 2):
        raise ValueError("Expected aligned (N,3) landmarks and (N,2) pixels")
    if len(xyz) < max(4, min_inliers):
        raise RuntimeError("Too few 3D-2D correspondences")
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    pixels = np.ascontiguousarray(pixels, dtype=np.float64)
    ok, rvec, tvec, indices = cv2.solvePnPRansac(
        xyz, pixels, K, None, iterationsCount=200,
        reprojectionError=threshold_px, confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or indices is None or len(indices) < min_inliers:
        raise RuntimeError("PnP RANSAC has insufficient inliers")
    indices = indices.reshape(-1)
    rvec, tvec = cv2.solvePnPRefineLM(xyz[indices], pixels[indices], K, None, rvec, tvec)
    R = cv2.Rodrigues(rvec)[0]
    t = tvec.reshape(3)
    predicted = project_points(xyz @ R.T + t, K)
    errors = np.linalg.norm(predicted - pixels, axis=1)
    keep = np.zeros(len(xyz), dtype=bool)
    keep[indices] = True
    keep &= np.isfinite(errors) & (errors <= threshold_px)
    if keep.sum() < min_inliers or keep.sum() < 0.5 * len(xyz):
        raise RuntimeError("PnP has insufficient geometrically consistent inliers")
    return Pose(R, t), keep


@dataclass(frozen=True)
class VOResult:
    status: str
    pose: Pose | None
    inliers: int
    landmarks: int
    keyframe: str | None = None  # why this frame became a keyframe, if it did


@dataclass
class _Anchor:
    pose: Pose
    observations: dict[int, np.ndarray]


class MonocularVO:
    """Bootstrap once with essential geometry, then track in a common scale.

    The world frame is the first accepted bootstrap camera. Only active
    landmark IDs and their pending anchor observations are retained. Update
    once per frame with observations from the same FeatureTracker instance.

    A landmark is deleted after max_strikes consecutive PnP rejections, so a
    single noisy frame does not erase it. When tracking is lost, the map is
    cleared and bootstrapping restarts from the lost frame. Each restart
    begins a new world frame and scale, and increments ``segment``.

    Selected frames are kept in ``keyframes`` for later optimization: both
    bootstrap views, then frames chosen by ``keyframe_reason``. The list
    belongs to the current segment and is cleared when tracking is lost.
    """

    def __init__(self, K: np.ndarray, *, min_initial_landmarks: int = 25,
                 min_pnp_inliers: int = 12, max_strikes: int = 3,
                 keyframe_parallax_px: float = 15.0,
                 keyframe_tracked_ratio: float = 0.5) -> None:
        self.K = np.asarray(K, dtype=np.float64).copy()
        if self.K.shape != (3, 3) or not np.isfinite(self.K).all():
            raise ValueError("Expected a finite 3x3 camera matrix")
        if min_initial_landmarks < 8 or min_pnp_inliers < 4:
            raise ValueError("Insufficient minimum landmark or inlier count")
        if max_strikes < 1:
            raise ValueError("max_strikes must be at least 1")
        self.max_strikes = max_strikes
        self.min_initial_landmarks = min_initial_landmarks
        self.min_pnp_inliers = min_pnp_inliers
        self.pose: Pose | None = None
        self.landmarks: dict[int, np.ndarray] = {}
        self._reference: tuple[np.ndarray, np.ndarray] | None = None
        self._anchors: list[_Anchor] = []
        self._strikes: dict[int, int] = {}
        self.segment = 0
        self.keyframe_parallax_px = keyframe_parallax_px
        self.keyframe_tracked_ratio = keyframe_tracked_ratio
        self.keyframes: list[Keyframe] = []
        self._frame_index = -1
        self._timestamp_ns: int | None = None
        self._reference_frame: tuple[int, int | None] | None = None

    def _set_reference(self, ids, points):
        """Remember this frame as the first view of the next bootstrap attempt."""
        self._reference = (ids.copy(), points.copy())
        self._reference_frame = (self._frame_index, self._timestamp_ns)

    def _lose(self, ids, points) -> VOResult:
        """Clear the map and restart bootstrapping from this frame."""
        self.pose = None
        self.landmarks = {}
        self._anchors = []
        self._strikes = {}
        self.keyframes = []
        self._set_reference(ids, points)
        self.segment += 1
        return self._result("lost")

    def _result(self, status: str, inliers: int = 0, keyframe: str | None = None) -> VOResult:
        return VOResult(status, self.pose if status == "tracking" else None,
                        inliers, len(self.landmarks), keyframe)

    def _triangulate(self, ids, p0, p1, relative, reference):
        xyz, depth = triangulate_two_view(p0, p1, self.K, relative.R, relative.t)
        angles = triangulation_parallax_deg(xyz, relative.R, relative.t)
        e0, e1 = two_view_reprojection_errors(xyz, p0, p1, self.K, relative.R, relative.t)
        keep = landmark_quality_mask(depth, angles, e0, e1)
        # Invert the reference world-to-camera transform.
        world_xyz = (xyz[keep] - reference.t) @ reference.R
        return {int(i): point for i, point in zip(ids[keep], world_xyz, strict=True)}

    def _initialize(self, ids, points):
        if self._reference is None:
            self._set_reference(ids, points)
            return self._result("initializing")
        common, p0, p1 = match_observations(*self._reference, ids, points)
        if len(common) < self.min_initial_landmarks:
            self._set_reference(ids, points)
            return self._result("initializing")
        if np.median(np.linalg.norm(p1 - p0, axis=1)) < 10:
            return self._result("initializing")
        try:
            E, mask = estimate_essential_matrix(p0, p1, self.K)
            R, t, mask = recover_relative_pose(E, p0, p1, self.K, mask)
            origin = Pose(np.eye(3), np.zeros(3))
            relative = Pose(R, t)
            landmarks = self._triangulate(common[mask], p0[mask], p1[mask], relative, origin)
        except (RuntimeError, cv2.error):
            return self._result("initializing")
        if len(landmarks) < self.min_initial_landmarks or len(landmarks) < 0.35 * len(common):
            return self._result("initializing")
        self.pose = relative
        self.landmarks = landmarks
        # Both bootstrap views become keyframes: they define the world frame
        # and scale, and every initial landmark is observed in both.
        reference_ids, reference_points = self._reference
        self.keyframes = [
            Keyframe(*self._reference_frame, origin, _as_observations(reference_ids, reference_points)),
            Keyframe(self._frame_index, self._timestamp_ns, relative, _as_observations(ids, points)),
        ]
        self._reference = None
        self._remember_unmapped(ids, points)
        return self._result("tracking", len(landmarks), keyframe="bootstrap")

    def _remember_unmapped(self, ids, points):
        anchored = {i for anchor in self._anchors for i in anchor.observations}
        pending = {int(i): p.copy() for i, p in zip(ids, points, strict=True)
                   if i not in self.landmarks and i not in anchored}
        if pending:
            self._anchors.append(_Anchor(self.pose, pending))

    def _replenish(self, observations):
        # Every anchor has a known pose in the same world frame, so new
        # landmarks inherit the scale established during initialization.
        for anchor in self._anchors:
            common = sorted((anchor.observations.keys() & observations.keys()) - self.landmarks.keys())
            if not common:
                anchor.observations.clear()
                continue
            relative = self.pose.relative_to(anchor.pose)
            if np.linalg.norm(relative.t) > 1e-6:
                p0 = np.array([anchor.observations[i] for i in common])
                p1 = np.array([observations[i] for i in common])
                self.landmarks.update(self._triangulate(
                    np.array(common, dtype=np.int64), p0, p1, relative, anchor.pose
                ))
            anchor.observations = {i: anchor.observations[i] for i in common
                                   if i not in self.landmarks}
        self._anchors = [a for a in self._anchors if a.observations]

    def update(self, ids: np.ndarray, points: np.ndarray,
               timestamp_ns: int | None = None) -> VOResult:
        """Consume one frame of tracked observations and return its pose/status.

        timestamp_ns is stored in keyframes; it is optional for live sources.
        """
        if ids.ndim != 1 or ids.dtype != np.int64 or points.shape != (len(ids), 2):
            raise ValueError("Expected aligned track IDs and pixel points")
        if len(np.unique(ids)) != len(ids) or not np.isfinite(points).all():
            raise ValueError("Expected unique IDs and finite coordinates")
        points = np.asarray(points, dtype=np.float32)
        self._frame_index += 1
        self._timestamp_ns = timestamp_ns
        if self.pose is None:
            return self._initialize(ids, points)

        observations = {int(i): p for i, p in zip(ids, points, strict=True)}
        common = sorted(self.landmarks.keys() & observations.keys())
        self.landmarks = {i: self.landmarks[i] for i in common}
        self._strikes = {i: n for i, n in self._strikes.items() if i in self.landmarks}
        if len(common) < self.min_pnp_inliers:
            return self._lose(ids, points)
        try:
            pose, keep = estimate_pnp(
                np.array([self.landmarks[i] for i in common]),
                np.array([observations[i] for i in common]), self.K,
                min_inliers=self.min_pnp_inliers,
            )
        except (RuntimeError, cv2.error):
            return self._lose(ids, points)
        self.pose = pose
        # A landmark rejected max_strikes times in a row is deleted. Its ID
        # is also excluded from this frame's new anchors, which prevents
        # immediate retriangulation of a match that just failed the pose
        # check. A landmark that is not yet deleted stays out of the anchors
        # because it is still in the map.
        rejected = {i for i, accepted in zip(common, keep) if not accepted}
        for i, accepted in zip(common, keep):
            if accepted:
                self._strikes.pop(i, None)
                continue
            self._strikes[i] = self._strikes.get(i, 0) + 1
            if self._strikes[i] >= self.max_strikes:
                del self.landmarks[i]
                del self._strikes[i]
                del observations[i]
        self._replenish(observations)
        self._remember_unmapped(
            np.array(list(observations), dtype=np.int64),
            np.array(list(observations.values()), dtype=np.float32),
        )
        reason = self._maybe_add_keyframe(observations, rejected)
        return self._result("tracking", int(keep.sum()), keyframe=reason)

    def apply_correction(self, pose: Pose, landmarks: dict[int, np.ndarray]) -> None:
        """Move the frontend into the backend's frame (lesson 8.5b, closing the loop).

        Call right after the current frame became a keyframe and the backend
        optimized it, so self.pose is that keyframe's pose in the frontend's frame.

        pose: the backend's optimized pose of that keyframe (world-to-camera, backend frame).
        landmarks: the backend's optimized positions (track ID -> world xyz) for some
            of this frontend's landmarks; they replace the frontend's values.

        Everything else the frontend keeps in its world frame moves by the same
        correction (old self.pose -> pose): the other landmarks, every keyframe's
        pose and every anchor's pose. Raises RuntimeError while not tracking.
        """
        
        # 1. Only a tracking frontend has a pose and a map to correct
        if self.pose is None:
            raise RuntimeError("apply_correction needs a tracking frontend")
        old = self.pose
        
        # 2. A pose p: the step from old to p, applied to the backend' pose
        def move_pose(p: Pose) -> Pose:
            step = p.relative_to(old)
            return Pose(step.R @ pose.R, step.R @ pose.t + step.t)
        
        # 3. A point x: into the old camera, back out into the world from the backend's camera
        def move_point(x: np.ndarray) -> np.ndarray:
            x_cam = old.R @ x + old.t
            return pose.R.T @ (x_cam - pose.t)
        
        # 4. Landmarks: the backend's value where it has one, otherwise moved
        self.landmarks = {i: np.asarray(landmarks[i], dtype=np.float64) if i in landmarks 
                            else move_point(x) for i, x in self.landmarks.items()}
        
        # 5. Every other pose the frontend keeps
        for keyframe in self.keyframes:
            keyframe.pose = move_pose(keyframe.pose)
        for anchor in self._anchors:
            anchor.pose = move_pose(anchor.pose)
            
        # 6. The current pose last: move_pose and move_point above still need the old one
        self.pose = pose
        
    def _maybe_add_keyframe(self, observations, rejected):
        """Store the current frame as a keyframe if keyframe_reason agrees.

        Observations of landmarks that failed this frame's PnP check are left
        out: in this frame they are outliers and must not reach the optimizer.
        """
        kept = {i: p for i, p in observations.items() if i not in rejected}
        ids = np.fromiter(kept, dtype=np.int64, count=len(kept))
        points = np.array(list(kept.values()), dtype=np.float32).reshape(-1, 2)
        latest = self.keyframes[-1]
        reason = keyframe_reason(
            latest.observations, ids, points, self._frame_index - latest.index,
            rotation=self.pose.relative_to(latest.pose).R, K=self.K,
            min_parallax_px=self.keyframe_parallax_px,
            min_tracked_ratio=self.keyframe_tracked_ratio,
        )
        if reason is not None:
            self.keyframes.append(Keyframe(
                self._frame_index, self._timestamp_ns, self.pose, _as_observations(ids, points)
            ))
        return reason


def _as_observations(ids: np.ndarray, points: np.ndarray) -> dict[int, np.ndarray]:
    """Copy aligned arrays into a track ID -> pixel dictionary."""
    return {int(i): p.copy() for i, p in zip(ids, points, strict=True)}
