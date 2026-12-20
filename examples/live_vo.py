"""Live monocular VO using a webcam or recorded EuRoC sequence."""

import argparse
import csv
from pathlib import Path
from time import perf_counter, sleep
from urllib.parse import urlsplit

import cv2
import numpy as np
import yaml

from monocular_vio.camera import PinholeIntrinsics, RadTanDistortion, undistort_image
from monocular_vio.datasets.euroc import (
    load_grayscale, read_cam0_index, read_cam0_intrinsics, read_cam0_distortion,
)
from monocular_vio.feature_tracker import FeatureTracker
from monocular_vio.vo import MonocularVO


def webcam_calibration(frame, path, camera_name="webcam"):
    height, width = frame.shape[:2]
    if path is None:
        focal = float(max(width, height))
        return (PinholeIntrinsics(width, height, focal, focal, (width - 1) / 2, (height - 1) / 2),
                RadTanDistortion(0, 0, 0, 0), f"Approximate {camera_name} calibration")
    with path.open() as stream:
        data = yaml.safe_load(stream)
    if list(data["resolution"]) != [width, height]:
        raise ValueError(f"Calibration resolution must match capture size {width}x{height}")
    if data.get("camera_model", "pinhole") != "pinhole":
        raise ValueError("Expected pinhole calibration")
    if data.get("distortion_model", "radial-tangential") != "radial-tangential":
        raise ValueError("Expected radial-tangential distortion")
    intrinsics = PinholeIntrinsics(width, height, *data["intrinsics"])
    distortion = RadTanDistortion(*data["distortion_coefficients"])
    return intrinsics, distortion, f"Calibrated {camera_name}"


def trajectory_panel(trajectory, height, width=480):
    """Show two coordinate-plane views of the camera-center trajectory."""
    panel = np.full((height, width, 3), (22, 23, 26), dtype=np.uint8)
    cv2.putText(panel, "Camera trajectory | arbitrary scale", (15, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1, cv2.LINE_AA)
    for index, (dimensions, label) in enumerate((((0, 2), "X-Z"), ((0, 1), "X-Y"))):
        top = 36 + index * (height - 36) // 2
        bottom = 36 + (index + 1) * (height - 36) // 2
        cv2.rectangle(panel, (12, top), (width - 12, bottom - 6), (64, 67, 74), 1)
        cv2.putText(panel, label, (22, top + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (210, 210, 210), 1, cv2.LINE_AA)
        if not trajectory:
            continue
        coords = np.asarray(trajectory)[:, dimensions]
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        center = (lo + hi) / 2
        extent = max(float((hi - lo).max()), 1e-3)
        scale = max(1, min(width - 70, bottom - top - 48)) / extent
        screen = (coords - center) * np.array([scale, -scale])
        screen += [width / 2, (top + bottom + 20) / 2]
        screen = np.rint(screen).astype(np.int32)
        if len(screen) > 1:
            cv2.polylines(panel, [screen], False, (90, 220, 100), 2, cv2.LINE_AA)
        cv2.circle(panel, tuple(screen[0]), 4, (230, 230, 230), -1)
        cv2.circle(panel, tuple(screen[-1]), 5, (0, 210, 255), -1)
    return panel


def open_phone_capture(url):
    """Open an FFmpeg-backed phone stream with bounded open/read waits."""
    return cv2.VideoCapture(
        url, cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
    )


def camera_frames(capture, camera_name, phone_url=None, reconnect_delay_s=1.0):
    """Yield grayscale camera frames; reconnect phone streams after read errors.

    The third item marks the first successfully decoded frame after reconnect,
    allowing the caller to reset tracking rather than bridge a long time gap.
    This generator owns and releases its current VideoCapture.
    """
    restarted = False
    try:
        while True:
            ok, bgr = capture.read()
            if ok and bgr is not None:
                yield None, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), restarted
                restarted = False
                continue

            if phone_url is None:
                raise RuntimeError(f"Could not read {camera_name} frame")

            print("Phone stream read failed; reconnecting...", flush=True)
            capture.release()
            while True:
                sleep(reconnect_delay_s)
                capture = open_phone_capture(phone_url)
                if capture.isOpened():
                    print("Phone stream reconnected; restarting VO segment.", flush=True)
                    restarted = True
                    break
                capture.release()
                print("Phone stream is still unavailable; retrying...", flush=True)
    finally:
        capture.release()


def main(phone_stream: bool = False):
    description = "Monocular VO using a phone camera streamed over Wi-Fi" if phone_stream else __doc__
    parser = argparse.ArgumentParser(description=description)
    if phone_stream:
        parser.add_argument("url", help="Phone's HTTP/MJPEG or RTSP video stream URL")
        parser.set_defaults(sequence=None, camera=None)
    else:
        source = parser.add_mutually_exclusive_group()
        source.add_argument("--camera", type=int, default=0)
        source.add_argument("--sequence", type=Path, help="EuRoC sequence directory")
        parser.set_defaults(url=None)
    parser.add_argument("--calibration", type=Path, help="Camera YAML, with resolution, intrinsics and distortion_coefficients")
    parser.add_argument("--max-corners", type=int, default=500)
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0: unlimited)")
    parser.add_argument("--headless", action="store_true", help="Run without opening a GUI")
    parser.add_argument("--trajectory", type=Path, help="Optional output CSV of estimated camera centers")
    args = parser.parse_args()
    if args.max_corners <= 0 or args.frames < 0:
        parser.error("Expected positive max-corners and nonnegative frames")
    if args.sequence is not None and args.calibration is not None:
        parser.error("EuRoC provides its own calibration")

    capture = None
    camera_name = "phone" if phone_stream else "webcam"
    if args.sequence is not None:
        records = read_cam0_index(args.sequence)
        intrinsics = read_cam0_intrinsics(args.sequence)
        distortion = read_cam0_distortion(args.sequence)
        calibration_label = "EuRoC calibration"
        frames = ((record.timestamp_ns, load_grayscale(record), False) for record in records)
    else:
        if phone_stream:
            try:
                url = urlsplit(args.url)
                valid_url = url.scheme.lower() in ("http", "https", "rtsp", "rtsps") and url.hostname
            except ValueError:
                valid_url = False
            if not valid_url:
                parser.error("Provide an HTTP/MJPEG or RTSP video stream URL.")
            capture = open_phone_capture(args.url)
        else:
            capture = cv2.VideoCapture(args.camera)
        if not capture.isOpened():
            capture.release()
            message = (
                "Could not open phone stream. Check the URL, Wi-Fi connection and streaming app."
                if phone_stream else "Could not open webcam. Try a different --camera index."
            )
            parser.exit(1, message + "\n")

        frames = camera_frames(
            capture, camera_name,
            phone_url=args.url if phone_stream else None,
        )
        # The generator owns reconnects; retain this initial handle as a
        # fallback so it is released even if iteration never starts.
        intrinsics = None

    tracker = FeatureTracker(max_corners=args.max_corners)
    vo = None
    trajectory = []
    tracking_count = 0
    processed = 0
    previous_status = None
    start = perf_counter()
    window = "Monocular visual odometry"
    stream = None
    try:
        if args.trajectory is not None:
            args.trajectory.parent.mkdir(parents=True, exist_ok=True)
            stream = args.trajectory.open("w", newline="")
            writer = csv.writer(stream)
            writer.writerow(["segment", "frame", "timestamp_ns", "status", "x", "y", "z", "keyframe"])
        segment = 0
        vo_segment = 0
        if not args.headless:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        for index, (timestamp, raw, source_restarted) in enumerate(frames):
            if source_restarted:
                if raw.shape != (intrinsics.height, intrinsics.width):
                    intrinsics, distortion, calibration_label = webcam_calibration(
                        raw, args.calibration, camera_name
                    )
                    print(calibration_label, flush=True)
                tracker = FeatureTracker(max_corners=args.max_corners)
                vo = None
                vo_segment = 0
                trajectory.clear()
                segment += 1
                previous_status = None
            if intrinsics is None:
                intrinsics, distortion, calibration_label = webcam_calibration(raw, args.calibration, camera_name)
                print(calibration_label, flush=True)
            if vo is None:
                vo = MonocularVO(intrinsics.K)
            image = undistort_image(raw, intrinsics, distortion)
            if tracker.previous_image is None:
                ids, points = tracker.initialize(image)
            else:
                ids, points = tracker.update(image)
            result = vo.update(ids, points, timestamp)
            processed += 1
            if vo.segment != vo_segment:
                # The VO lost tracking and restarts in a new world frame and scale.
                vo_segment = vo.segment
                trajectory.clear()
                segment += 1
            if result.pose is not None:
                if not trajectory:
                    trajectory.append(np.zeros(3))
                trajectory.append(result.pose.center.copy())
                tracking_count += 1
            if result.status != previous_status or index % 30 == 0:
                print(f"Frame {index}: {result.status}, {result.inliers} inliers, "
                      f"{result.landmarks} landmarks", flush=True)
                previous_status = result.status
            if stream is not None:
                center = result.pose.center.tolist() if result.pose is not None else [""] * 3
                writer.writerow([segment, index, timestamp, result.status, *center, result.keyframe or ""])

            if not args.headless:
                overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                for track_id, point in zip(ids, points, strict=True):
                    color = (0, 220, 0) if int(track_id) in vo.landmarks else (0, 165, 255)
                    cv2.circle(overlay, tuple(np.rint(point).astype(int)), 3, color, 1, cv2.LINE_AA)
                cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 70), (0, 0, 0), -1)
                lines = [calibration_label,
                         f"{result.status.upper()} | map {result.landmarks} | inliers {result.inliers} | keyframes {len(vo.keyframes)}",
                         "Move sideways to initialize | R: reset | Q / Esc: exit"]
                for i, line in enumerate(lines):
                    cv2.putText(overlay, line, (8, 18 + i * 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(window, np.hstack((overlay, trajectory_panel(trajectory, overlay.shape[0]))))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("r"):
                    tracker = FeatureTracker(max_corners=args.max_corners)
                    vo = None
                    vo_segment = 0
                    trajectory.clear()
                    segment += 1
            if args.frames and processed >= args.frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if stream is not None:
            stream.close()
        if capture is not None:
            capture.release()
        close_frames = getattr(frames, "close", None)
        if close_frames is not None:
            close_frames()
        if not args.headless:
            cv2.destroyAllWindows()
    print(f"Processed {processed} frames, {tracking_count} estimated poses, "
          f"{perf_counter() - start:.2f} seconds.")


if __name__ == "__main__":
    main()
