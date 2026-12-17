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
) -> np.ndarray:
    """Detect corners and return float32 pixel coordinates shaped (N, 2).

    Input is a nonempty 2D uint8 grayscale image. For this lesson, pass the
    undistorted image so output points use its ideal pinhole pixel grid.
    Each row is (u, v): horizontal coordinate first, vertical coordinate second.

    Parameters correspond to OpenCV's maxCorners, qualityLevel, minDistance,
    and blockSize. quality_level is relative to the strongest corner score;
    min_distance is in pixels and block_size is the gradient-matrix window size.
    Use the Shi-Tomasi score by setting useHarrisDetector=False.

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

    
    features = cv2.goodFeaturesToTrack(
        image,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        blockSize=block_size,
        useHarrisDetector=False,
    )
    
    if features is None:
        return np.empty((0, 2), dtype = np.float32)
    
    return features.reshape(-1, 2)