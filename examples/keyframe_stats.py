"""Summarize the keyframes in a live_vo.py trajectory CSV, using EuRoC ground truth.

Reports how many keyframes each rule created, how far apart they are in
frames and in metres, and how often they occur at different flight speeds.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from monocular_vio.datasets.euroc import read_cam0_extrinsics, read_groundtruth
from monocular_vio.evaluation import groundtruth_camera_positions, interpolate_positions

SPEED_BANDS = ((0.0, 0.1, "hovering  <0.1 m/s"), (0.1, 0.5, "slow  0.1-0.5 m/s"),
               (0.5, np.inf, "fast    >0.5 m/s"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="EuRoC sequence directory")
    parser.add_argument("trajectory", type=Path, help="CSV written by live_vo.py --trajectory")
    args = parser.parse_args()

    with args.trajectory.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["status"] == "tracking"]
    times = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    reasons = np.array([row["keyframe"] for row in rows])
    segments = np.array([int(row["segment"]) for row in rows])
    frames = np.array([int(row["frame"]) for row in rows])

    groundtruth = read_groundtruth(args.sequence)
    p_WC = groundtruth_camera_positions(groundtruth, read_cam0_extrinsics(args.sequence))
    truth, valid = interpolate_positions(groundtruth.timestamps_ns, p_WC, times)

    is_keyframe = reasons != ""
    print(f"Tracked frames: {len(rows)}   keyframes: {is_keyframe.sum()} "
          f"({100 * is_keyframe.mean():.1f}% of frames)")
    for reason in ("bootstrap", "parallax", "overlap"):
        print(f"  {reason:>9}: {np.sum(reasons == reason)}")

    # Gaps between consecutive keyframes of the same segment. Bootstrap
    # keyframes are included because the next keyframe is measured from them.
    gaps_frames, gaps_metres = [], []
    for segment in np.unique(segments):
        chosen = np.flatnonzero(is_keyframe & (segments == segment))
        gaps_frames += np.diff(frames[chosen]).tolist()
        ok = valid[chosen]
        gaps_metres += np.linalg.norm(np.diff(truth[chosen][ok], axis=0), axis=1).tolist()
    gaps_frames, gaps_metres = np.array(gaps_frames), np.array(gaps_metres)
    print(f"\nFrames between keyframes: median {np.median(gaps_frames):.0f}, "
          f"min {gaps_frames.min()}, max {gaps_frames.max()}")
    print(f"Metres between keyframes: median {np.median(gaps_metres):.2f}, "
          f"10% {np.percentile(gaps_metres, 10):.2f}, 90% {np.percentile(gaps_metres, 90):.2f}")

    # Speed of each tracked frame from ground truth, then keyframe rate per band.
    speed = np.full(len(rows), np.nan)
    inner = valid[1:] & valid[:-1] & (segments[1:] == segments[:-1])
    step = np.linalg.norm(np.diff(truth, axis=0), axis=1) / (np.diff(times) * 1e-9)
    speed[1:][inner] = step[inner]
    print("\nKeyframes per second by flight speed:")
    for low, high, label in SPEED_BANDS:
        band = (speed >= low) & (speed < high)
        seconds = band.sum() / 20.0  # EuRoC cam0 runs at 20 Hz
        if seconds:
            print(f"  {label}: {np.sum(band & is_keyframe) / seconds:5.2f}/s "
                  f"over {seconds:5.1f} s")


if __name__ == "__main__":
    main()
