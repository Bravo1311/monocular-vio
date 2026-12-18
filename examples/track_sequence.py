"""Run the feature tracker across consecutive EuRoC frames."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from monocular_vio.camera import undistort_image
from monocular_vio.datasets.euroc import (
    load_grayscale,
    read_cam0_distortion,
    read_cam0_index,
    read_cam0_intrinsics,
)
from monocular_vio.feature_tracker import FeatureTracker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence_dir", type=Path)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--max-corners", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    records = read_cam0_index(args.sequence_dir)
    if not 1 <= args.frames <= len(records):
        parser.error(f"frames must be between 1 and {len(records)}")
    if args.max_corners <= 0:
        parser.error("max-corners must be positive")

    intrinsics = read_cam0_intrinsics(args.sequence_dir)
    distortion = read_cam0_distortion(args.sequence_dir)
    tracker = FeatureTracker(max_corners=args.max_corners)
    previous_observations = {}
    seen_ids = set()
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep one row per observation and its exact timestamp for later geometry.
    with (output_dir / "observations.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "timestamp_ns", "track_id", "u", "v"])

        for index, record in enumerate(records[:args.frames]):
            image = undistort_image(load_grayscale(record), intrinsics, distortion)

            if index == 0:
                ids, points = tracker.initialize(image)
            else:
                ids, points = tracker.update(image)

            current_observations = {
                int(track_id): point for track_id, point in zip(ids, points, strict=True)
            }
            retained = current_observations.keys() & previous_observations.keys()
            fresh = current_observations.keys() - previous_observations.keys()
            lost = previous_observations.keys() - current_observations.keys()
            if len(current_observations) != len(ids) or len(ids) > args.max_corners:
                raise RuntimeError("Invalid active track count or duplicate IDs")
            if fresh & seen_ids:
                raise RuntimeError("A retired track ID was reused")
            seen_ids.update(fresh)

            for track_id, (u, v) in current_observations.items():
                writer.writerow([index, record.timestamp_ns, track_id, float(u), float(v)])

            print(f"Frame {index:4d}: active={len(ids):3d}, "
                  f"retained={len(retained):3d}, new={len(fresh):3d}, lost={len(lost):3d}")

            # Draw the last frame for inspection. Green points survived the
            # preceding transition; orange points are newly detected.
            if index == args.frames - 1:
                overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                for track_id, point in current_observations.items():
                    end = tuple(int(round(value)) for value in point)
                    if track_id in retained:
                        start = tuple(int(round(value)) for value in previous_observations[track_id])
                        cv2.line(overlay, start, end, (0, 255, 0), 1, cv2.LINE_AA)
                        color = (0, 255, 0)
                    else:
                        color = (0, 165, 255)
                    cv2.circle(overlay, end, 3, color, 1, cv2.LINE_AA)
                if not cv2.imwrite(str(output_dir / "last_frame.png"), overlay):
                    raise OSError("Could not save final frame")

            previous_observations = current_observations

    print(f"Processed {args.frames} frames; {len(seen_ids)} distinct IDs assigned.")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
