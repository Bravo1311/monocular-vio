"""Evaluate a live_vo.py trajectory CSV against EuRoC ground truth (ATE).

Each VO segment has its own world frame and scale, so each is aligned to
ground truth separately with a similarity transform before measuring error.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from monocular_vio.datasets.euroc import (
    read_cam0_extrinsics, read_cam0_index, read_groundtruth,
)
from monocular_vio.evaluation import (
    absolute_trajectory_error, groundtruth_camera_positions, interpolate_positions,
)


def read_trajectory(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {segment: (timestamps_ns, positions)} for rows with a pose."""
    segments = defaultdict(lambda: ([], []))
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "tracking":
                continue
            times, positions = segments[int(row["segment"])]
            times.append(int(row["timestamp_ns"]))
            positions.append([float(row["x"]), float(row["y"]), float(row["z"])])
    return {segment: (np.array(times, dtype=np.int64), np.array(positions))
            for segment, (times, positions) in sorted(segments.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="EuRoC sequence directory")
    parser.add_argument("trajectory", type=Path, help="CSV written by live_vo.py --trajectory")
    parser.add_argument("--min-poses", type=int, default=20,
                        help="Skip segments with fewer evaluable poses (default 20)")
    args = parser.parse_args()

    groundtruth = read_groundtruth(args.sequence)
    p_WC = groundtruth_camera_positions(groundtruth, read_cam0_extrinsics(args.sequence))
    camera_times = np.array([r.timestamp_ns for r in read_cam0_index(args.sequence)], dtype=np.int64)
    _, has_truth = interpolate_positions(groundtruth.timestamps_ns, p_WC, camera_times)

    print(f"{'segment':>7} {'poses':>6} {'path m':>7} {'scale':>7} "
          f"{'RMSE m':>7} {'median':>7} {'max':>7} {'RMSE %':>7}")
    all_errors, evaluated, skipped = [], 0, 0
    for segment, (times, positions) in read_trajectory(args.trajectory).items():
        truth, valid = interpolate_positions(groundtruth.timestamps_ns, p_WC, times)
        times, positions, truth = times[valid], positions[valid], truth[valid]
        if len(times) < args.min_poses:
            skipped += len(times)
            continue
        try:
            error = absolute_trajectory_error(positions, truth)
        except ValueError as problem:  # e.g. a short, straight segment
            print(f"{segment:>7} {len(times):>6}  skipped: {problem}")
            skipped += len(times)
            continue
        all_errors.append(error.errors)
        evaluated += len(times)
        print(f"{segment:>7} {len(times):>6} {error.path_length:>7.2f} {error.scale:>7.3f} "
              f"{error.rmse:>7.3f} {error.median:>7.3f} {error.max:>7.3f} "
              f"{100 * error.rmse / error.path_length:>6.1f}%")

    total = int(has_truth.sum())
    print(f"\nFrames with ground truth: {total}")
    print(f"Evaluated poses:          {evaluated} ({100 * evaluated / total:.1f}%)"
          f"{f', plus {skipped} in short segments' if skipped else ''}")
    if all_errors:
        errors = np.concatenate(all_errors)
        print(f"Combined ATE RMSE:        {np.sqrt(np.mean(errors ** 2)):.3f} m")


if __name__ == "__main__":
    main()
