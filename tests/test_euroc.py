"""Tests for the first EuRoC loader exercise; no dataset download needed."""

import pytest

from monocular_vio.datasets.euroc import parse_camera_row


def test_preserves_single_nanosecond_precision(tmp_path):
    # Synthetic timestamp: float conversion would lose the final nanosecond.
    row = ["1403636579763555585", "frame.png"]
    record = parse_camera_row(row, tmp_path)

    assert type(record.timestamp_ns) is int
    assert record.timestamp_ns == 1403636579763555585


def test_uses_csv_filename_and_strips_surrounding_whitespace(tmp_path):
    # The filename is deliberately different from the timestamp.
    row = [" 1403636579763555584 ", " frame_A.png "]
    record = parse_camera_row(row, tmp_path)

    assert record.image_path == tmp_path / "frame_A.png"


@pytest.mark.parametrize("row", [[], ["123"], ["123", "frame.png", "extra"]])
def test_rejects_wrong_column_count(tmp_path, row):
    with pytest.raises(ValueError, match="Expected timestamp and filename"):
        parse_camera_row(row, tmp_path)
