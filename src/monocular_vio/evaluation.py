"""Compare estimated camera trajectories with dataset ground truth."""

from dataclasses import dataclass

import numpy as np

from monocular_vio.datasets.euroc import GroundTruth
from monocular_vio.transforms import quaternion_to_rotation


def groundtruth_camera_positions(groundtruth: GroundTruth, T_BS: np.ndarray) -> np.ndarray:
    """Return p_WC, the camera optical center in the world, per ground-truth row.

    Ground truth tracks the body (IMU) origin. The camera sits at the fixed
    offset p_BC = T_BS[:3, 3] in body coordinates, so for every sample

        p_WC = p_WB + R_WB @ p_BC.

    Only the translation of T_BS is needed for positions; its rotation would
    be needed for camera orientation. Returns float64 (N, 3).
    """
    T_BS = np.asarray(T_BS, dtype=np.float64)
    if T_BS.shape != (4, 4) or not np.isfinite(T_BS).all():
        raise ValueError("Expected a finite 4x4 T_BS")
    R_WB = quaternion_to_rotation(groundtruth.q_WB)
    p_BC = T_BS[:3, 3]
    # R_WB is (N,3,3); R_WB @ p_BC rotates the same body offset by each orientation.
    return groundtruth.p_WB + R_WB @ p_BC


def interpolate_positions(
    timestamps_ns: np.ndarray,
    positions: np.ndarray,
    query_ns: np.ndarray,
    *,
    max_gap_ns: int = 20_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate sampled positions at query timestamps.

    timestamps_ns: strictly increasing int64 (N,), N >= 2.
    positions: float (N, 3), aligned with timestamps_ns.
    query_ns: int64 (M,), any order.

    Returns (interpolated, valid): float64 (M, 3) and Boolean (M,).
    A query is valid if it lies within [timestamps_ns[0], timestamps_ns[-1]]
    and its two neighbouring samples are at most max_gap_ns apart. Invalid
    rows are NaN; nothing is extrapolated or bridged across a dropout.

    Time differences are formed in int64 before converting to float, so
    nanosecond precision is preserved despite epoch-sized timestamps.
    """
    timestamps_ns = np.asarray(timestamps_ns)
    query_ns = np.asarray(query_ns)
    positions = np.asarray(positions, dtype=np.float64)
    if timestamps_ns.dtype != np.int64 or query_ns.dtype != np.int64:
        raise ValueError("Timestamps must be int64 nanoseconds")
    if timestamps_ns.ndim != 1 or len(timestamps_ns) < 2 or query_ns.ndim != 1:
        raise ValueError("Expected at least two sample times and one-dimensional queries")
    if np.any(np.diff(timestamps_ns) <= 0):
        raise ValueError("Sample timestamps must be strictly increasing")
    if positions.shape != (len(timestamps_ns), 3) or not np.isfinite(positions).all():
        raise ValueError("Expected finite positions shaped (N, 3)")
    if max_gap_ns <= 0:
        raise ValueError("max_gap_ns must be positive")

    # Index of the first sample strictly after each query, clipped so that
    # (before, after) is always a valid pair, including queries exactly on
    # the first or last sample.
    after = np.clip(np.searchsorted(timestamps_ns, query_ns, side="right"), 1, len(timestamps_ns) - 1)
    before = after - 1
    t0 = timestamps_ns[before]
    span = timestamps_ns[after] - t0
    valid = (
        (query_ns >= timestamps_ns[0]) & (query_ns <= timestamps_ns[-1])
        & (span <= max_gap_ns)
    )

    alpha = (query_ns - t0).astype(np.float64) / span.astype(np.float64)
    interpolated = (1 - alpha)[:, None] * positions[before] + alpha[:, None] * positions[after]
    interpolated[~valid] = np.nan
    return interpolated, valid


def umeyama_alignment(
    source: np.ndarray, target: np.ndarray, *, with_scale: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Find s, R, t minimizing sum_i || target_i - (s * R @ source_i + t) ||^2.

    source, target: corresponding points, float (N, 3), N >= 3.
    with_scale=False fixes s = 1 (a rigid alignment, for metric estimates).

    Returns (s, R, t): positive float, proper rotation (3, 3) with det +1,
    and translation (3,). Closed-form solution of Umeyama (1991).

    Raises ValueError if the points are collinear or coincident, because
    the rotation about their common line is then undetermined.
    """
    x = np.asarray(source, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or x.shape != y.shape or len(x) < 3:
        raise ValueError("Expected corresponding (N, 3) point sets with N >= 3")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Points must be finite")

    # 1. Centering removes translation from the problem.
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mean_x, y - mean_y

    # 2. Cross-covariance: how target directions co-vary with source directions.
    covariance = yc.T @ xc / len(x)
    U, d, Vt = np.linalg.svd(covariance)
    if d[1] <= 1e-9 * max(d[0], 1e-300):
        raise ValueError("Points are collinear or coincident; rotation is undetermined")

    # 3. Best rotation U @ V.T, with the last axis flipped if that would be a reflection.
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt

    # 4. Best scale: projected spread of the target over spread of the source.
    variance_x = np.mean(np.sum(xc * xc, axis=1))
    s = float(np.sum(d * np.diag(S)) / variance_x) if with_scale else 1.0

    # 5. Translation maps the scaled, rotated source centroid onto the target centroid.
    t = mean_y - s * R @ mean_x
    return s, R, t


@dataclass(frozen=True)
class TrajectoryError:
    """Absolute trajectory error of one aligned trajectory segment.

    errors: per-pose distance after alignment [m], float64 (N,).
    scale: metres per estimate unit found by the alignment (1 if rigid).
    path_length: length of the ground-truth path over these poses [m].
    """

    errors: np.ndarray
    scale: float
    path_length: float

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.errors ** 2)))

    @property
    def median(self) -> float:
        return float(np.median(self.errors))

    @property
    def max(self) -> float:
        return float(self.errors.max())


def absolute_trajectory_error(
    estimated: np.ndarray, groundtruth: np.ndarray, *, with_scale: bool = True,
) -> TrajectoryError:
    """Align estimated positions onto ground truth and measure what remains.

    Both inputs are corresponding camera positions shaped (N, 3), already
    matched by timestamp and expressed in a single estimate frame. A
    monocular segment needs with_scale=True because its scale is arbitrary.
    """
    s, R, t = umeyama_alignment(estimated, groundtruth, with_scale=with_scale)
    aligned = s * np.asarray(estimated, dtype=np.float64) @ R.T + t
    errors = np.linalg.norm(aligned - groundtruth, axis=1)
    path_length = float(np.linalg.norm(np.diff(groundtruth, axis=0), axis=1).sum())
    return TrajectoryError(errors=errors, scale=s, path_length=path_length)
