"""Detect Shi-Tomasi corners on one undistorted EuRoC cam0 frame."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence_dir", type=Path, help="Sequence folder containing mav0/")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--max-corners", type=int, default=300)
    parser.add_argument("--quality-level", type=float, default=0.01)
    parser.add_argument("--min-distance", type=float, default=15.0, help="Corner spacing in pixels")
    parser.add_argument("--block-size", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    records = read_cam0_index(args.sequence_dir)
    if not 0 <= args.frame_index < len(records):
        parser.error(f"frame-index must be between 0 and {len(records) - 1}")
    record = records[args.frame_index]
    intrinsics = read_cam0_intrinsics(args.sequence_dir)
    distortion = read_cam0_distortion(args.sequence_dir)
    corrected = undistort_image(load_grayscale(record), intrinsics, distortion)
    parameters = {
        "max_corners": args.max_corners,
        "quality_level": args.quality_level,
        "min_distance": args.min_distance,
        "block_size": args.block_size,
    }
    points = detect_shi_tomasi(corrected, **parameters)

    # Draw on a color copy. Stored coordinates remain float32 in (u, v) order.
    overlay = cv2.cvtColor(corrected, cv2.COLOR_GRAY2BGR)
    for u, v in points:
        cv2.circle(overlay, (int(round(u)), int(round(v))), 3, (0, 255, 0), 1, cv2.LINE_AA)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    preview = output_dir / "corners.png"
    if not cv2.imwrite(str(preview), overlay):
        raise OSError(f"Failed to write preview: {preview}")
    np.save(output_dir / "points.npy", points, allow_pickle=False)
    metadata = {
        "sequence_dir": str(args.sequence_dir.expanduser().resolve()),
        "frame_index": args.frame_index,
        "timestamp_ns": record.timestamp_ns,
        "source_image": str(record.image_path),
        "detector": "Shi-Tomasi",
        "parameters": parameters,
        "point_count": len(points),
        "point_order": ["u", "v"],
        "point_model": "undistorted pixels",
        "K": intrinsics.K.tolist(),
        "effective_distortion": [0.0, 0.0, 0.0, 0.0],
    }
    (output_dir / "detection.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Frame: {args.frame_index}; timestamp [ns]: {record.timestamp_ns}")
    print(f"Parameters: {parameters}")
    print(f"Detected points: {len(points)}; shape: {points.shape}; dtype: {points.dtype}")
    print("Coordinate model: undistorted pixels, K unchanged, zero distortion.")
    print(f"Saved overlay: {preview}")
    print(f"Saved coordinates: {output_dir / 'points.npy'}")
    print(f"Saved metadata: {output_dir / 'detection.json'}")


if __name__ == "__main__":
    main()
