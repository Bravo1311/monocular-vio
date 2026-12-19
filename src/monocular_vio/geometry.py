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


def recover_relative_pose(
    E: np.ndarray,
    points0: np.ndarray,
    points1: np.ndarray,
    K: np.ndarray,
    inliers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover relative rotation, unit translation and a refined inlier mask.

    Use the same undistorted pixel arrays and K as essential estimation.
    Return R10 shaped (3, 3), t10 shaped (3,), and a Boolean (N,) mask.
    X1 = R10 @ X0 + t10 in the chosen monocular scale. The center of
    camera 1 expressed in camera 0 is -R10.T @ t10.

    OpenCV selects a pose using positive-depth and finite-distance checks.
    It modifies its input/output mask, so pass a separate uint8 array.
    """
    if E.shape != (3, 3) or not np.isfinite(E).all() or np.linalg.norm(E) == 0:
        raise ValueError("Expected a finite nonzero 3x3 essential matrix")
    if points0.ndim != 2 or points0.shape[1] != 2 or points0.shape != points1.shape:
        raise ValueError("Expected corresponding (N, 2) point arrays")
    for points in (points0, points1):
        if points.dtype not in (np.float32, np.float64) or not np.isfinite(points).all():
            raise ValueError("Expected finite floating-point coordinates")
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("Expected a valid camera matrix K")
    if inliers.shape != (len(points0),) or inliers.dtype != np.bool_:
        raise ValueError("Expected a Boolean inlier mask aligned with the points")
    if inliers.sum() < 5:
        raise ValueError("At least five RANSAC inliers are required")

    pose_input_mask = inliers.astype(np.uint8).reshape(-1, 1)

    count, R, t, mask = cv2.recoverPose(
        E,
        points0,
        points1,
        cameraMatrix=K,
        mask=pose_input_mask,
    )

    if R is None or t is None or mask is None or count < 5:
        raise RuntimeError("Pose recovery has insufficient cheirality inliers")
    pose_inliers = mask.reshape(-1).astype(bool) & inliers
    if pose_inliers.sum() < 5:
        raise RuntimeError("Pose recovery has insufficient cheirality inliers")
    t = t.reshape(3)
    return R, t, pose_inliers


def triangulate_two_view(
    points0: np.ndarray,
    points1: np.ndarray,
    K: np.ndarray,
    R10: np.ndarray,
    t10: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate paired undistorted pixels in camera 0 coordinates.

    X1 = R10 @ X0 + t10. The translation sets reconstruction scale.
    Returns float64 points shaped (N, 3) and an aligned Boolean valid mask
    requiring finite coordinates and positive depth in both cameras.
    Rows with no finite Euclidean solution contain NaN. Parallax and
    reprojection-error filtering are separate operations.
    """
    if points0.ndim != 2 or points0.shape[1] != 2 or points0.shape != points1.shape:
        raise ValueError("Expected corresponding (N, 2) point arrays")
    for points in (points0, points1):
        if points.dtype not in (np.float32, np.float64) or not np.isfinite(points).all():
            raise ValueError("Expected finite floating-point coordinates")
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("Expected a valid camera matrix K")
    if R10.shape != (3, 3) or not np.isfinite(R10).all():
        raise ValueError("Expected a finite 3x3 rotation matrix")
    if t10.shape != (3,) or not np.isfinite(t10).all() or np.linalg.norm(t10) == 0:
        raise ValueError("Expected a finite nonzero translation shaped (3,)")
    if len(points0) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=bool)

    # Construct projection matrices
    P0 = K @ np.column_stack((np.eye(3), np.zeros(3)))
    P1 = K @ np.column_stack((R10, t10))

    # Triangulate corresponding image points
    homogeneous = cv2.triangulatePoints(
        P0.astype(np.float64),
        P1.astype(np.float64),
        points0.T.astype(np.float64),
        points1.T.astype(np.float64),
    )

    # Convert (X, Y, Z, W) to Cartesian coordinates, avoiding division by zero.
    w = homogeneous[3]
    finite = np.isfinite(homogeneous).all(axis=0) & (np.abs(w) > 1e-10)
    xyz = np.full((len(points0), 3), np.nan, dtype=np.float64)
    xyz[finite] = (homogeneous[:3, finite] / w[finite]).T

    # Check depths using the same frame convention as the projection matrices.
    xyz1 = xyz @ R10.T + t10
    valid = (
        finite & np.isfinite(xyz).all(axis=1) & np.isfinite(xyz1).all(axis=1)
        & (xyz[:, 2] > 0) & (xyz1[:, 2] > 0)
    )
    return xyz, valid


def triangulation_parallax_deg(
    xyz: np.ndarray,
    R10: np.ndarray,
    t10: np.ndarray,
) -> np.ndarray:
    """Return one viewing-ray angle in degrees per camera-0 landmark.

    Camera 0 is at the origin and camera 1 is at -R10.T @ t10.
    Both rays are expressed in camera 0 coordinates. Undefined angles
    (nonfinite points or points at a camera center) are represented by NaN.
    The angles are invariant under a common positive scale change.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Expected 3D points shaped (N, 3)")
    if R10.shape != (3, 3) or not np.isfinite(R10).all():
        raise ValueError("Expected a finite 3x3 rotation matrix")
    if t10.shape != (3,) or not np.isfinite(t10).all():
        raise ValueError("Expected a finite translation shaped (3,)")

    center1 = -R10.T @ t10
    rays0 = xyz
    rays1 = xyz - center1
    lengths0 = np.linalg.norm(rays0, axis=1)
    lengths1 = np.linalg.norm(rays1, axis=1)
    valid = (
        np.isfinite(rays0).all(axis=1) & np.isfinite(rays1).all(axis=1)
        & np.isfinite(lengths0) & np.isfinite(lengths1)
        & (lengths0 > 0) & (lengths1 > 0)
    )
    angles = np.full(len(xyz), np.nan, dtype=np.float64)
    if not valid.any():
        return angles

    unit0 = rays0[valid] / lengths0[valid, None]
    unit1 = rays1[valid] / lengths1[valid, None]

    cos_theta = np.sum(unit0 * unit1, axis=1)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    theta_rad = np.arccos(cos_theta)
    angles[valid] = np.degrees(theta_rad)

    return angles


def project_points(xyz_camera: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project camera-frame 3D points into ideal pinhole pixel coordinates.

    Input shape is (N, 3), output shape is (N, 2), with float64 coordinates.
    Points with nonpositive depth or nonfinite coordinates produce NaN rows.
    The input points must already be expressed in the camera's optical frame.
    """
    if xyz_camera.ndim != 2 or xyz_camera.shape[1] != 3:
        raise ValueError("Expected camera-frame points shaped (N, 3)")
    if (
        K.shape != (3, 3) or not np.isfinite(K).all()
        or not np.array_equal(K[2], [0, 0, 1])
        or K[0, 0] <= 0 or K[1, 1] <= 0
    ):
        raise ValueError("Expected valid pinhole intrinsics K")

    valid = np.isfinite(xyz_camera).all(axis=1) & (xyz_camera[:, 2] > 0)
    pixels = np.full((len(xyz_camera), 2), np.nan, dtype=np.float64)
    if not valid.any():
        return pixels

    homogeneous = xyz_camera[valid] @ K.T

    pixels[valid] = homogeneous[:, :2] / homogeneous[:, 2:3]
    return pixels


def two_view_reprojection_errors(
    xyz: np.ndarray,
    points0: np.ndarray,
    points1: np.ndarray,
    K: np.ndarray,
    R10: np.ndarray,
    t10: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one pixel-distance error per landmark for each camera.

    xyz is expressed in camera 0 coordinates. All three input point arrays
    have matching rows. Each returned error vector is shaped (N,).
    Unprojectable points have infinite errors in the affected camera.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Expected 3D points shaped (N, 3)")
    for points in (points0, points1):
        if points.shape != (len(xyz), 2) or not np.isfinite(points).all():
            raise ValueError("Expected finite pixel observations aligned with landmarks")
    if R10.shape != (3, 3) or not np.isfinite(R10).all():
        raise ValueError("Expected a finite 3x3 rotation matrix")
    if t10.shape != (3,) or not np.isfinite(t10).all():
        raise ValueError("Expected a finite translation shaped (3,)")

    predicted0 = project_points(xyz, K)
    xyz1 = xyz @ R10.T + t10
    predicted1 = project_points(xyz1, K)

    errors0 = np.linalg.norm(predicted0 - points0, axis=1)
    errors1 = np.linalg.norm(predicted1 - points1, axis=1)

    errors0[~np.isfinite(errors0)] = np.inf
    errors1[~np.isfinite(errors1)] = np.inf
    return errors0, errors1


def landmark_quality_mask(
    depth_valid: np.ndarray,
    parallax_deg: np.ndarray,
    errors0: np.ndarray,
    errors1: np.ndarray,
    *,
    min_parallax_deg: float = 2.0,
    max_error_px: float = 1.0,
) -> np.ndarray:
    """Combine landmark quality checks into one aligned Boolean mask.

    Require positive depth in both cameras, sufficient finite parallax,
    and finite nonnegative reprojection errors within the threshold in
    both images. Every input has shape (N,).
    """
    if depth_valid.ndim != 1 or depth_valid.dtype != np.bool_:
        raise ValueError("Expected a one-dimensional Boolean depth mask")
    if any(values.shape != depth_valid.shape for values in (parallax_deg, errors0, errors1)):
        raise ValueError("Quality arrays must have matching shapes")
    if not np.isfinite(min_parallax_deg) or not 0 <= min_parallax_deg <= 180:
        raise ValueError("min_parallax_deg must be between 0 and 180")
    if not np.isfinite(max_error_px) or max_error_px < 0:
        raise ValueError("max_error_px must be finite and nonnegative")

    finite = (
        np.isfinite(parallax_deg) & np.isfinite(errors0) & np.isfinite(errors1)
        & (parallax_deg <= 180) & (errors0 >= 0) & (errors1 >= 0)
    )

    # YOUR IMPLEMENTATION:
    # Combine depth_valid and finite with the three inclusive threshold checks.
    # Return one Boolean value for each input landmark.
    return (
        depth_valid & finite
        & (parallax_deg >= min_parallax_deg)
        & (errors0 <= max_error_px)
        & (errors1 <= max_error_px)
    )
