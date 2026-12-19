"""Rotation representations shared by datasets, evaluation and the backend."""

import numpy as np


def quaternion_to_rotation(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert Hamilton unit quaternions (w, x, y, z) to rotation matrices.

    Accepts one quaternion shaped (4,) or a batch shaped (N, 4) and returns
    (3, 3) or (N, 3, 3) float64 matrices. q and -q give the same rotation.
    Input quaternions must already be unit length (within 1e-6); this
    function does not silently normalize.

    For q_AB, the result is R_AB, which rotates B-frame vectors into frame A:
    v_A = R_AB @ v_B, equivalent to v_A = q_AB * v_B * conj(q_AB).
    """
    q = np.asarray(q_wxyz, dtype=np.float64)
    if q.shape[-1] != 4 or q.ndim not in (1, 2):
        raise ValueError("Expected quaternions shaped (4,) or (N, 4)")
    if not np.isfinite(q).all():
        raise ValueError("Quaternions must be finite")
    if np.abs(np.linalg.norm(q, axis=-1) - 1.0).max(initial=0.0) > 1e-6:
        raise ValueError("Quaternions must be unit length")

    w, x, y, z = np.moveaxis(q, -1, 0)
    R = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)
    return R
