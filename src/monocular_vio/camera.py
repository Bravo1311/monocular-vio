"""Camera model parameters independent of dataset and ROS interfaces."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class PinholeIntrinsics:
    """Pinhole parameters for a fixed image resolution.

    width and height are positive integer pixel counts. Focal lengths and
    principal-point coordinates are in pixels. The camera frame uses x right,
    y down, z forward; image coordinates use u right, v down.

    These parameters describe ideal projection. Raw image points still need
    lens-distortion handling before applying the ideal pinhole equations.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        for name in ("width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("fx", "fy", "cx", "cy"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("fx and fy must be positive")

    @property
    def K(self) -> np.ndarray:
        """Return a fresh 3x3 float64 intrinsic matrix for ideal projection."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class RadTanDistortion:
    """Four-parameter radial-tangential distortion in normalized coordinates.

    k1 and k2 are radial coefficients; p1 and p2 are tangential coefficients.
    Coefficients are dimensionless and can be zero or negative. This class
    stores calibration parameters; it does not transform points or images.
    """

    k1: float
    k2: float
    p1: float
    p2: float

    def __post_init__(self) -> None:
        for name in ("k1", "k2", "p1", "p2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")

    @property
    def coefficients(self) -> np.ndarray:
        """Return a fresh float64 vector [k1, k2, p1, p2] for OpenCV."""
        return np.array([self.k1, self.k2, self.p1, self.p2], dtype=np.float64)
