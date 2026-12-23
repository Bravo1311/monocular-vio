"""Run the frontend on a EuRoC sequence and feed its keyframes to the C++ backend.

Lesson 8.5a, open loop: the frontend runs exactly as in lesson 5 and never
hears back from the backend. Every keyframe it makes is also handed to
``Backend``; the bootstrap pair goes in with the frontend's bootstrap landmarks.

Writes four trajectory CSVs (the format of live_vo.py --trajectory, readable by
evaluate_trajectory.py), so like is compared with like:

    frontend.csv          every frame, frontend pose (the lesson-5 baseline)
    frontend_kf.csv       keyframes only, frontend pose
    backend_online.csv    keyframes, backend pose right after the keyframe was added
                          (what a drone would get at that moment)
    backend_smoothed.csv  keyframes, the backend's last estimate before the
                          keyframe left the window (after all later keyframes helped)
    keyframes.csv         one row per keyframe: what the backend did with it
                          (factors, outliers removed, landmarks created, window size, time)

With --closed-loop (lesson 8.5b) the frontend hears back: after every keyframe
the backend accepted, MonocularVO.apply_correction moves the frontend into the
backend's frame (the optimized pose of that keyframe; its landmarks move with
it), so the frontend no longer drifts away from the backend.

If the backend refuses a keyframe (too few known landmarks), it is restarted
from the frontend's current state: the last two keyframes and the frontend's
landmarks seen by both. It stays in the frontend's world frame and scale, so
the CSVs keep the frontend's segment numbers.

Run inside the Docker image after building gtsam_vio:
    source /ws/install/setup.bash
    python examples/backend_euroc.py /data/euroc/MH_01_easy --out /tmp/run
    python examples/evaluate_trajectory.py /data/euroc/MH_01_easy /tmp/run/backend_smoothed.csv
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from monocular_vio.backend import Backend
from monocular_vio.camera import undistort_image
from monocular_vio.datasets.euroc import (
    load_grayscale, read_cam0_distortion, read_cam0_index, read_cam0_intrinsics,
)
from monocular_vio.feature_tracker import FeatureTracker
from monocular_vio.vo import MonocularVO

HEADER = ["segment", "frame", "timestamp_ns", "status", "x", "y", "z", "keyframe"]


def bootstrap_landmarks(vo: MonocularVO, first, second) -> dict[int, np.ndarray]:
    """The frontend's landmarks observed by both keyframes (world frame)."""
    shared = first.observations.keys() & second.observations.keys()
    return {j: vo.landmarks[j] for j in shared if j in vo.landmarks}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequence", type=Path, help="EuRoC sequence directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for the CSVs")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0: all)")
    parser.add_argument("--max-corners", type=int, default=500)
    parser.add_argument("--lag", type=float, default=4.0, help="Backend window length [s]")
    parser.add_argument("--closed-loop", action="store_true",
                        help="Feed the backend's pose and landmarks back into the frontend (lesson 8.5b)")
    args = parser.parse_args()

    records = read_cam0_index(args.sequence)
    if args.frames:
        records = records[:args.frames]
    intrinsics = read_cam0_intrinsics(args.sequence)
    distortion = read_cam0_distortion(args.sequence)
    tracker = FeatureTracker(max_corners=args.max_corners)
    vo = MonocularVO(intrinsics.K)
    backend = Backend(intrinsics.K, lag_s=args.lag)

    frontend_rows, frontend_kf_rows, online_rows, log_rows = [], [], [], []
    smoothed: dict[int, list] = {}          # frame -> row, overwritten while in the window
    in_window: list = []                    # keyframes whose smoothed pose may still change
    segment = 0
    counts = {"keyframes": 0, "refused": 0, "restarts": 0, "created": 0, "outliers": 0, "used": 0}
    backend_seconds = 0.0
    start = perf_counter()

    def row(keyframe, center, reason):
        return [segment, keyframe.index, keyframe.timestamp_ns, "tracking", *center, reason]

    def record_backend(keyframe, reason):
        """Online pose now; refresh the smoothed pose of every keyframe still in the window."""
        online_rows.append(row(keyframe, backend.pose(keyframe.index).center, reason))
        in_window.append((segment, keyframe, reason))
        still = []
        for seg, kf, why in in_window:
            if seg == segment and backend.has_pose(kf.index):
                smoothed[kf.index] = [seg, kf.index, kf.timestamp_ns, "tracking",
                                      *backend.pose(kf.index).center, why]
                still.append((seg, kf, why))
        in_window[:] = still

    def feed_back(keyframe):
        """Closed loop: move the frontend onto the backend's estimate of this keyframe.

        Pose only: no backend landmarks are sent ({}), so apply_correction moves
        every frontend landmark rigidly. Copying the backend's landmarks made the
        frontend worse (MH_01 0.153 m vs 0.093 m) and broke it right after the
        bootstrap, where two close views barely fix a landmark's depth
        (docs/concepts.md section 25).
        """
        if not args.closed_loop:
            return
        vo.apply_correction(backend.pose(keyframe.index), {})

    def restart_from_frontend(reason):
        """Re-bootstrap the backend on the last two frontend keyframes (same world frame, scale)."""
        first, second = vo.keyframes[-2], vo.keyframes[-1]
        backend.reset()
        in_window.clear()
        backend.add(first)
        backend.add(second, bootstrap_landmarks(vo, first, second))
        record_backend(first, reason)
        record_backend(second, reason)
        feed_back(second)

    for index, record in enumerate(records):
        image = undistort_image(load_grayscale(record), intrinsics, distortion)
        ids, points = tracker.initialize(image) if tracker.previous_image is None else tracker.update(image)
        result = vo.update(ids, points, record.timestamp_ns)
        if vo.segment != segment:          # frontend lost tracking: new world frame and scale
            segment = vo.segment
            backend.reset()
            in_window.clear()
        if result.pose is not None:
            frontend_rows.append([segment, index, record.timestamp_ns, "tracking", *result.pose.center,
                                  result.keyframe or ""])
        if not result.keyframe:
            continue

        tic = perf_counter()
        if result.keyframe == "bootstrap":
            for kf in vo.keyframes:
                frontend_kf_rows.append(row(kf, kf.pose.center, "bootstrap"))
            counts["keyframes"] += 2
            restart_from_frontend("bootstrap")
        else:
            kf = vo.keyframes[-1]
            frontend_kf_rows.append(row(kf, kf.pose.center, result.keyframe))
            counts["keyframes"] += 1
            try:
                stats = backend.add(kf)
                counts["created"] += stats["landmarks_created"]
                counts["outliers"] += stats["outliers_removed"]
                counts["used"] += stats["observations_used"]
                record_backend(kf, result.keyframe)
                feed_back(kf)
                log_rows.append([segment, kf.index, kf.timestamp_ns, result.keyframe, len(kf.observations),
                                 stats["observations_used"], stats["outliers_removed"], stats["landmarks_created"],
                                 backend.core.num_landmarks(), backend.core.num_poses(),
                                 round(1000 * (perf_counter() - tic)), 0])
            except RuntimeError as problem:
                counts["refused"] += 1
                counts["restarts"] += 1
                print(f"frame {index}: backend refused keyframe ({problem}); restarting from frontend", flush=True)
                restart_from_frontend("restart")
                log_rows.append([segment, kf.index, kf.timestamp_ns, "restart", len(kf.observations),
                                 0, 0, 0, backend.core.num_landmarks(), backend.core.num_poses(),
                                 round(1000 * (perf_counter() - tic)), 1])
        backend_seconds += perf_counter() - tic

        if index % 300 == 0:
            print(f"frame {index}: segment {segment}, keyframes {counts['keyframes']}, "
                  f"backend landmarks {backend.core.num_landmarks()}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    smoothed_rows = [smoothed[f] for f in sorted(smoothed)]
    for name, rows in [("frontend", frontend_rows), ("frontend_kf", frontend_kf_rows),
                       ("backend_online", online_rows), ("backend_smoothed", smoothed_rows)]:
        with (args.out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(rows)

    with (args.out / "keyframes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["segment", "frame", "timestamp_ns", "reason", "tracks", "factors", "outliers_removed",
                         "landmarks_created", "window_landmarks", "window_poses", "backend_ms", "refused"])
        writer.writerows(log_rows)

    elapsed = perf_counter() - start
    fed = max(counts["keyframes"], 1)
    print(f"\n{len(records)} frames in {elapsed:.0f} s; frontend segments: {segment + 1}")
    print(f"keyframes {counts['keyframes']}, backend refused {counts['refused']} (restarts {counts['restarts']})")
    print(f"per keyframe: {counts['used'] / fed:.0f} factors, {counts['created'] / fed:.1f} new landmarks, "
          f"{counts['outliers'] / fed:.2f} outliers removed, {1000 * backend_seconds / fed:.0f} ms backend")
    print(f"CSVs in {args.out}")


if __name__ == "__main__":
    main()
