"""Track detected corners across one pair of undistorted EuRoC frames."""

import argparse
import json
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
from monocular_vio.features import detect_shi_tomasi
from monocular_vio.tracking import track_lk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence_dir", type=Path, help="Sequence folder containing mav0/")
    parser.add_argument("--frame-index", type=int, default=0, help="First frame index")
    parser.add_argument("--frame-step", type=int, default=1, help="Positive index gap to second frame")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    records = read_cam0_index(args.sequence_dir)
    next_index = args.frame_index + args.frame_step
    if not 0 <= args.frame_index < next_index < len(records):
        parser.error("Require 0 <= frame-index < frame-index + frame-step < frame count")
    first_record, second_record = records[args.frame_index], records[next_index]
    intrinsics = read_cam0_intrinsics(args.sequence_dir)
    distortion = read_cam0_distortion(args.sequence_dir)
    first = undistort_image(load_grayscale(first_record), intrinsics, distortion)
    second = undistort_image(load_grayscale(second_record), intrinsics, distortion)
    detector_parameters = {
        "max_corners": 300, "quality_level": 0.01,
        "min_distance": 15.0, "block_size": 7,
    }
    previous_points = detect_shi_tomasi(first, **detector_parameters)
    next_points, success = track_lk(
        first, second, previous_points, window_size=(21, 21), max_level=3
    )

    # This mask controls visualization, not correspondence-quality verification.
    height, width = second.shape
    drawable = (
        success & np.isfinite(next_points).all(axis=1)
        & (next_points[:, 0] >= 0) & (next_points[:, 0] < width)
        & (next_points[:, 1] >= 0) & (next_points[:, 1] < height)
    )
    overlay = cv2.cvtColor(second, cv2.COLOR_GRAY2BGR)
    for previous_point, next_point in zip(previous_points[drawable], next_points[drawable]):
        start = tuple(int(round(value)) for value in previous_point)
        end = tuple(int(round(value)) for value in next_point)
        cv2.line(overlay, start, end, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(overlay, start, 2, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(overlay, end, 2, (0, 255, 0), 1, cv2.LINE_AA)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    preview = output_dir / "flow.png"
    if not cv2.imwrite(str(preview), overlay):
        raise OSError(f"Failed to write preview: {preview}")
    np.savez_compressed(
        output_dir / "tracks.npz", previous_points=previous_points,
        next_points=next_points, lk_success=success, drawable=drawable,
    )
    # Subtract exact timestamps before converting to seconds.
    dt_ns = second_record.timestamp_ns - first_record.timestamp_ns
    displacement = next_points[drawable] - previous_points[drawable]
    median_displacement = (
        float(np.median(np.linalg.norm(displacement, axis=1))) if len(displacement) else None
    )
    metadata = {
        "sequence_dir": str(args.sequence_dir.expanduser().resolve()),
        "frame_indices": [args.frame_index, next_index],
        "timestamps_ns": [first_record.timestamp_ns, second_record.timestamp_ns],
        "dt_ns": dt_ns,
        "detector_parameters": detector_parameters,
        "tracker_parameters": {
            "window_size": [21, 21], "max_level": 3,
            "max_iterations": 30, "epsilon_px": 0.01,
        },
        "input_point_count": len(previous_points),
        "lk_success_count": int(success.sum()),
        "drawable_count": int(drawable.sum()),
        "median_drawable_displacement_px": median_displacement,
        "point_order": ["u", "v"],
        "point_model": "undistorted pixels",
        "K": intrinsics.K.tolist(),
        "effective_distortion": [0.0, 0.0, 0.0, 0.0],
        "validation": "Forward LK only; no backward or geometric verification.",
    }
    (output_dir / "tracking.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Frames: {args.frame_index} -> {next_index}; dt [s]: {dt_ns * 1e-9:.9f}")
    print(f"Detected: {len(previous_points)}; LK successes: {int(success.sum())}; drawable: {int(drawable.sum())}")
    print(f"Median drawable displacement [px]: {median_displacement}")
    print("Overlay on second frame: red starts, green ends, yellow displacement segments.")
    print("LK success is not a verified match; no backward or geometric check has run.")
    print(f"Saved: {preview}")
    print(f"Saved: {output_dir / 'tracks.npz'}")
    print(f"Saved: {output_dir / 'tracking.json'}")


if __name__ == "__main__":
    main()
