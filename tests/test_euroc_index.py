"""Index-reader tests with synthetic metadata; no real images are decoded."""

import pytest

from monocular_vio.datasets.euroc import read_cam0_index


@pytest.fixture
def make_sequence(tmp_path):
    """Create a tiny EuRoC-shaped folder for one test."""
    def make(csv_text, image_names=()):
        sequence = tmp_path / "sequence"
        camera = sequence / "mav0" / "cam0"
        images = camera / "data"
        images.mkdir(parents=True)
        (camera / "data.csv").write_text(csv_text, encoding="utf-8")
        for name in image_names:
            (images / name).touch()
        return sequence

    return make


def test_reads_csv_skipping_comments_and_blank_lines(make_sequence):
    sequence = make_sequence(
        " #timestamp [ns],filename\r\n"
        "\r\n"
        "   \r\n"
        "1403636579763555585, frame_A.png \r\n"
        "# another comment\r\n"
        "1403636579813555585,frame_B.png\r\n",
        ["frame_A.png", "frame_B.png"],
    )
    records = read_cam0_index(sequence)

    assert [record.timestamp_ns for record in records] == [
        1403636579763555585, 1403636579813555585
    ]
    image_dir = sequence / "mav0" / "cam0" / "data"
    assert [record.image_path for record in records] == [
        image_dir / "frame_A.png", image_dir / "frame_B.png"
    ]
    assert all(record.image_path.is_absolute() for record in records)


@pytest.mark.parametrize("second_timestamp", [100, 99])
def test_rejects_duplicate_or_decreasing_timestamps(make_sequence, second_timestamp):
    sequence = make_sequence(
        f"100,first.png\n{second_timestamp},second.png\n",
        ["first.png", "second.png"],
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        read_cam0_index(sequence)


def test_rejects_missing_image(make_sequence):
    sequence = make_sequence("100,missing.png\n")
    with pytest.raises(FileNotFoundError, match="missing.png"):
        read_cam0_index(sequence)


@pytest.mark.parametrize("csv_text", ["", "#timestamp [ns],filename\n\n   \n"])
def test_rejects_empty_index(make_sequence, csv_text):
    sequence = make_sequence(csv_text)
    with pytest.raises(ValueError, match="No camera records"):
        read_cam0_index(sequence)


@pytest.mark.parametrize("row", ["not-a-timestamp,frame.png", "100,frame.png,extra"])
def test_malformed_row_reports_csv_line(make_sequence, row):
    sequence = make_sequence(f"#timestamp [ns],filename\n{row}\n")
    with pytest.raises(ValueError, match=r"data\.csv:2"):
        read_cam0_index(sequence)


def test_rejects_missing_csv(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_cam0_index(tmp_path)
