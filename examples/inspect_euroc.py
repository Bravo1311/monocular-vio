"""Inspect a EuRoC cam0 index, optionally checking images and saving a preview."""

import argparse
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from monocular_vio.datasets.euroc import load_grayscale, read_cam0_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sequence_dir", type=Path, help="EuRoC sequence directory containing mav0/"
    )
    parser.add_argument(
        "--check-images", action="store_true",
        help="Decode all frames one at a time and verify consistent shape and uint8 type",
    )
    parser.add_argument(
        "--preview", type=Path,
        help="Save the first decoded grayscale frame as a PNG",
    )
    args = parser.parse_args()
    records = read_cam0_index(args.sequence_dir)

    print("Camera: cam0")
    print(f"Frames: {len(records)}")
    print(f"First timestamp [ns]: {records[0].timestamp_ns}")
    print(f"Last timestamp [ns]: {records[-1].timestamp_ns}")
    print(f"First image: {records[0].image_path}")
    print("All referenced image files exist; timestamps are strictly increasing.")

    if args.check_images or args.preview is not None:
        image = load_grayscale(records[0])
        expected_shape = image.shape
        if image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError(f"Expected a 2D uint8 image: {records[0].image_path}")
        print(f"First image shape (height, width): {image.shape}; dtype: {image.dtype}")

        if args.preview is not None:
            preview = args.preview.expanduser().resolve()
            if preview.suffix.lower() != ".png":
                raise ValueError("The preview path must end in .png")
            preview.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(preview), image):
                raise OSError(f"Failed to write preview: {preview}")
            print(f"Raw grayscale preview: {preview}")

        if args.check_images:
            # Keep only the current decoded array, rather than a list of images.
            for record in records:
                image = load_grayscale(record)
                if image.shape != expected_shape or image.dtype != np.uint8:
                    raise ValueError(f"Inconsistent image shape or dtype: {record.image_path}")
            print(f"Decoded and validated all {len(records)} images.")

    if len(records) < 2:
        print("At least two records are needed to report timing.")
        return

    # Subtract exact integers before converting intervals to floating point.
    duration_ns = records[-1].timestamp_ns - records[0].timestamp_ns
    intervals_ns = [
        current.timestamp_ns - previous.timestamp_ns
        for previous, current in zip(records, records[1:])
    ]
    duration_s = duration_ns * 1e-9
    print(f"Duration [s]: {duration_s:.9f}")
    print(f"Interval min / median / max [ns]: "
          f"{min(intervals_ns)} / {median(intervals_ns):.1f} / {max(intervals_ns)}")
    print(f"Mean frame rate [Hz]: {(len(records) - 1) / duration_s:.6f}")


if __name__ == "__main__":
    main()
