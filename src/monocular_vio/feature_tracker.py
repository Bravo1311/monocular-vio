"""Stateful feature tracking on undistorted grayscale images."""

import numpy as np

from monocular_vio.features import build_detection_mask, detect_shi_tomasi
from monocular_vio.tracking import (
    allocate_track_ids,
    propagate_track_ids,
    track_lk_forward_backward,
)


class FeatureTracker:
    """Maintain the latest frame, active feature observations and ID counter."""

    def __init__(self, max_corners: int = 300) -> None:
        if type(max_corners) is not int or max_corners <= 0:
            raise ValueError("max_corners must be a positive integer")

        self.max_corners = max_corners
        self.previous_image: np.ndarray | None = None
        self.previous_points = np.empty((0, 2), dtype=np.float32)
        self.previous_ids = np.empty((0,), dtype=np.int64)
        self.next_id = 0

    def initialize(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Initialize from a new sequence's first undistorted image.

        Return aligned (ids, points) arrays. A featureless first image is valid
        and produces empty arrays. The initialization is allowed once per
        tracker instance, so IDs cannot accidentally reset mid-sequence.
        The tracker owns its stored image and returns copies of observations.
        """
        if self.previous_image is not None:
            raise RuntimeError("FeatureTracker is already initialized")

        # Detect at most self.max_corners on image.
        corners = detect_shi_tomasi(
                image, 
                max_corners=self.max_corners,
            )
        
        # Allocate len(points) IDs starting from self.next_id.
        ids, next_id = allocate_track_ids(len(corners), self.next_id)
        
        # Save the tracker state
        self.previous_image = image.copy()
        self.previous_points = corners
        self.previous_ids = ids
        self.next_id = next_id
        
        return self.previous_ids.copy(), self.previous_points.copy()


    def update(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Track into the next undistorted frame, then replenish lost points.

        Returns aligned (ids, points) copies at the current frame. The image
        resolution must match the initialization frame. Surviving IDs stay
        paired with their positions. Newly detected features receive fresh IDs.
        """
        if self.previous_image is None:
            raise RuntimeError("Initialize FeatureTracker before updating")

        # 1. Track existing features into the current frame
        forward_points, keep, _ = track_lk_forward_backward(
            self.previous_image,
            image,
            self.previous_points,
        )
        
        # 2. Preserve surviving feature IDs
        ids, points = propagate_track_ids(
            self.previous_ids,
            forward_points,
            keep,
        )
        
        # 3. Calculate how many new features are needed
        missing = self.max_corners - len(points)
        next_id = self.next_id
        
        # 4. Replenish lost features
        if missing > 0:
            mask = build_detection_mask(
                image.shape,
                points,
                exclusion_radius=15,
            )
            
            new_points = detect_shi_tomasi(
                image,
                max_corners=missing,
                mask=mask,
            )
            
            new_ids, next_id = allocate_track_ids(
                len(new_points), next_id
            )
            
            # Combine survivors and new features
            points = np.concatenate((points, new_points), axis=0)
            ids = np.concatenate((ids, new_ids))
            
        # 5. Update the tracker state
        self.previous_image = image.copy()
        self.previous_points = points
        self.previous_ids = ids
        self.next_id = next_id
        
        # 6. Return current observations
        return ids.copy(), points.copy()
