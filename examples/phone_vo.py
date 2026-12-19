"""Run monocular VO using a phone's HTTP/MJPEG or RTSP stream."""

from live_vo import main

if __name__ == "__main__":
    main(phone_stream=True)
