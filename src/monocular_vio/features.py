"""Single-image feature detection, independent of dataset and ROS interfaces."""

import cv2
import numpy as np


def detect_shi_tomasi(
    image: np.ndarray,
    *,
    max_corners: int = 300,
    quality_level: float = 0.01,
    min_distance: float = 15.0,
    block_size: int = 7,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Detect corners and return float32 pixel coordinates shaped (N, 2).

    Input is a nonempty 2D uint8 grayscale image. For this lesson, pass the
    undistorted image so output points use its ideal pinhole pixel grid.
    Each row is (u, v): horizontal coordinate first, vertical coordinate second.

    Parameters correspond to OpenCV's maxCorners, qualityLevel, minDistance,
    and blockSize. quality_level is relative to the strongest corner score;
    min_distance is in pixels and block_size is the gradient-matrix window size.
    Use the Shi-Tomasi score by setting useHarrisDetector=False.

    An optional uint8 mask must have the same shape as the image. Nonzero
    pixels allow candidate corners; the original image supplies the gradients.

    Return an empty float32 array shaped (0, 2) if no corners are detected.
    Keep floating-point coordinates; rounding is only for visualization.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 2
        or image.dtype != np.uint8
        or image.size == 0
    ):
        raise ValueError("Expected a nonempty 2D uint8 grayscale image")

    if mask is not None and (
        not isinstance(mask, np.ndarray)
        or mask.shape != image.shape
        or mask.dtype != np.uint8
    ):
        raise ValueError("Expected a uint8 mask of the same shape as the image")


    features = cv2.goodFeaturesToTrack(
        image,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        mask=mask,
        blockSize=block_size,
        useHarrisDetector=False,
    )

    if features is None:
        return np.empty((0, 2), dtype = np.float32)

    return features.reshape(-1, 2)


def build_detection_mask(
    image_shape: tuple[int, int],
    surviving_points: np.ndarray,
    exclusion_radius: int,
) -> np.ndarray:
    """Build a uint8 candidate mask for the next corner detection pass.

    image_shape is (height, width). The points are finite (u, v) pixel
    coordinates shaped (N, 2). Each exclusion disk is centered on the
    nearest integer pixel. Zero marks excluded pixels and 255 marks eligible
    pixels. Disks that cross the image boundary are clipped.
    """
    if surviving_points.ndim != 2 or surviving_points.shape[1] != 2:
        raise ValueError("Expected surviving points shaped (N, 2)")
    if not np.isfinite(surviving_points).all():
        raise ValueError("Surviving points must be finite")
    if type(exclusion_radius) is not int or exclusion_radius < 0:
        raise ValueError("exclusion_radius must be a nonnegative integer")

    mask = np.full(image_shape, 255, dtype=np.uint8)
    if len(surviving_points) == 0:
        return mask

    for u, v in surviving_points:
        center = (int(round(u)), int(round(v)))

        cv2.circle(
            mask,
            center,
            exclusion_radius,
            color=0,
            thickness=-1
        )

    return mask
