"""Camera calibration and image geometry independent of dataset and ROS interfaces."""

from dataclasses import dataclass
from numbers import Integral, Real

import cv2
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


def undistort_image(
    image: np.ndarray,
    intrinsics: PinholeIntrinsics,
    distortion: RadTanDistortion,
) -> np.ndarray:
    """Undistort one raw grayscale image, preserving image size and K.

    Input pixels belong to the distorted camera model (K, D). Output pixels
    belong to the ideal model (K, zero distortion), with the same camera
    orientation and calibrated image size. OpenCV samples the raw image
    using bilinear interpolation; output locations without source pixels
    are filled with zeros. The field of view can change under this warp.

    The input array is not modified. The returned array has the same shape
    and uint8 dtype. Use the same intrinsics.K with output pixels, and do
    not apply the original distortion coefficients to those pixels again.

    Raises:
        ValueError: If image is not 2D uint8 or its size differs from the
            calibrated image resolution.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a 2D uint8 grayscale image")
    expected_shape = (intrinsics.height, intrinsics.width)
    if image.shape != expected_shape:
        raise ValueError(
            f"Image shape {image.shape} does not match calibrated shape {expected_shape}"
        )

    K = intrinsics.K
    return cv2.undistort(image, K, distortion.coefficients, newCameraMatrix=K)
