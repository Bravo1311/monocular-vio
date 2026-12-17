"""Save a raw EuRoC frame and its undistorted image using the same K."""

import argparse
from pathlib import Path

import cv2

from monocular_vio.camera import undistort_image
from monocular_vio.datasets.euroc import (
    load_grayscale,
    read_cam0_distortion,
    read_cam0_index,
    read_cam0_intrinsics,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence_dir", type=Path, help="Sequence folder containing mav0/")
    parser.add_argument("--frame-index", type=int, default=0, help="Zero-based frame index")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for PNG previews")
    args = parser.parse_args()

    records = read_cam0_index(args.sequence_dir)
    if not 0 <= args.frame_index < len(records):
        parser.error(f"frame-index must be between 0 and {len(records) - 1}")
    record = records[args.frame_index]
    intrinsics = read_cam0_intrinsics(args.sequence_dir)
    distortion = read_cam0_distortion(args.sequence_dir)
    raw = load_grayscale(record)
    corrected = undistort_image(raw, intrinsics, distortion)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, image in (("raw.png", raw), ("undistorted.png", corrected)):
        path = output_dir / name
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Failed to write image: {path}")
        print(f"Saved: {path}")

    print(f"Frame: {args.frame_index}; timestamp [ns]: {record.timestamp_ns}")
    print(f"Output shape (height, width): {corrected.shape}; dtype: {corrected.dtype}")
    print("K input = K output:")
    print(intrinsics.K)
    print("Input D [k1, k2, p1, p2]:", distortion.coefficients)
    print("Output distortion model: zero distortion.")


if __name__ == "__main__":
    main()
