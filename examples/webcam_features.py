"""Display live Shi-Tomasi detection or persistent LK tracks from a webcam."""

import argparse
from time import perf_counter

import cv2

from monocular_vio.feature_tracker import FeatureTracker
from monocular_vio.features import detect_shi_tomasi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--mode", choices=("detect", "track"), default="detect")
    parser.add_argument("--max-corners", type=int, default=300)
    parser.add_argument("--show-ids", action="store_true", help="Label persistent IDs in track mode")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("camera index must be nonnegative")
    if args.max_corners <= 0:
        parser.error("max-corners must be positive")

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        capture.release()
        parser.exit(1, f"Could not open camera {args.camera}. Check the device index and permissions.\n")

    tracker = FeatureTracker(max_corners=args.max_corners) if args.mode == "track" else None
    previous_observations = {}
    window = "Monocular VIO - Webcam features"
    last_time = perf_counter()
    fps = 0.0

    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                parser.exit(1, "Could not read a webcam frame.\n")

            # Use the webcam's own pixel grid for this visual demo.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            overlay = frame.copy()

            if tracker is None:
                points = detect_shi_tomasi(gray, max_corners=args.max_corners)
                for u, v in points:
                    center = (int(round(u)), int(round(v)))
                    cv2.circle(overlay, center, 3, (0, 255, 0), 1, cv2.LINE_AA)
                status = f"Detected: {len(points)}"
            else:
                if tracker.previous_image is None:
                    ids, points = tracker.initialize(gray)
                else:
                    ids, points = tracker.update(gray)

                # Persistent IDs let us recover the previous position of a track,
                # even if filtering has changed its row index.
                current_observations = {
                    int(track_id): point for track_id, point in zip(ids, points, strict=True)
                }
                retained = current_observations.keys() & previous_observations.keys()
                for track_id, (u, v) in current_observations.items():
                    center = (int(round(u)), int(round(v)))
                    color = (0, 165, 255)
                    if track_id in retained:
                        start = tuple(int(round(value)) for value in previous_observations[track_id])
                        cv2.line(overlay, start, center, (0, 255, 0), 1, cv2.LINE_AA)
                        color = (0, 255, 0)
                    cv2.circle(overlay, center, 3, color, 1, cv2.LINE_AA)
                    if args.show_ids:
                        cv2.putText(overlay, str(track_id), (center[0] + 4, center[1] - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
                status = (f"Active: {len(ids)}  Retained: {len(retained)}  "
                          f"New: {len(ids) - len(retained)}")
                previous_observations = current_observations

            now = perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-9)
            fps = instant_fps if fps == 0.0 else 0.9 * fps + 0.1 * instant_fps
            last_time = now
            cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 48), (0, 0, 0), -1)
            cv2.putText(overlay, f"{args.mode.upper()} | {status} | {fps:.1f} FPS", (8, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            guide = "Q / Esc: exit"
            if tracker is not None:
                guide += " | Green: retained | Orange: new"
            cv2.putText(overlay, guide, (8, 38), cv2.FONT_HERSHEY_SIMPLEX,
                        0.43, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, overlay)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
