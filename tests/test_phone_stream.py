import numpy as np
import pytest

from examples import live_vo


class _FakeCapture:
    def __init__(self, *, opened=True, read_result=None):
        self.opened = opened
        self.read_result = read_result or (False, None)
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        return self.read_result

    def release(self):
        self.released = True


def test_phone_frame_source_reconnects_and_marks_first_frame(monkeypatch):
    first = _FakeCapture(read_result=(False, None))
    replacement = _FakeCapture(
        read_result=(True, np.full((4, 6, 3), 127, dtype=np.uint8))
    )
    monkeypatch.setattr(live_vo, "sleep", lambda _: None)
    monkeypatch.setattr(live_vo, "open_phone_capture", lambda _url: replacement)

    frames = live_vo.camera_frames(
        first, "phone", phone_url="http://phone.test/video"
    )
    timestamp, gray, restarted = next(frames)

    assert timestamp is None
    assert gray.shape == (4, 6)
    assert gray.dtype == np.uint8
    assert restarted is True
    assert first.released is True

    frames.close()
    assert replacement.released is True


def test_non_phone_frame_source_still_raises_on_read_failure():
    capture = _FakeCapture(read_result=(False, None))
    frames = live_vo.camera_frames(capture, "webcam")

    with pytest.raises(RuntimeError, match="Could not read webcam frame"):
        next(frames)

    assert capture.released is True
