"""EuRoC camera metadata parsing, developed one component at a time."""

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from monocular_vio.camera import PinholeIntrinsics, RadTanDistortion


@dataclass(frozen=True)
class CameraRecord:
    """One camera measurement's original timestamp and image location.

    timestamp_ns is an integer number of nanoseconds in the dataset clock.
    image_path identifies an image file; constructing a record does not load it.
    """

    timestamp_ns: int
    image_path: Path


def parse_camera_row(row: list[str], image_dir: Path) -> CameraRecord:
    """Convert one two-column camera CSV data row into a record.

    The caller supplies a data row, excluding comments and blank lines.
    Strip surrounding field whitespace, preserve the integer timestamp,
    and use the filename supplied by the CSV. Image existence and timestamp
    ordering are checked by read_cam0_index.

    Raises:
        ValueError: If the row has the wrong number of columns or its
            timestamp cannot be parsed as an integer.
    """
    if len(row) != 2:
        raise ValueError(f"Expected timestamp and filename, got {len(row)} columns")

    timestamp_text, filename = (field.strip() for field in row)
    ts = int(timestamp_text)
    path = Path(image_dir) / filename
    return CameraRecord(ts, path)


def read_cam0_index(sequence_dir: str | Path) -> list[CameraRecord]:
    """Read and validate the monocular camera index in EuRoC ASL format.

    Args:
        sequence_dir: Folder containing mav0/, for example MH_01_easy/.

    Returns:
        Nonempty records in CSV order, with integer nanosecond timestamps
        and absolute image paths. Image pixels are not loaded.

    Raises:
        FileNotFoundError: If the index or a referenced image is missing.
        ValueError: If a data row is malformed, the index is empty, or
            timestamps are not strictly increasing.
    """
    sequence_dir = Path(sequence_dir).expanduser().resolve()
    camera_dir = sequence_dir / "mav0" / "cam0"
    csv_path = camera_dir / "data.csv"
    image_dir = camera_dir / "data"
    records: list[CameraRecord] = []

    # newline="" lets csv.reader handle the dataset's CRLF line endings.
    # utf-8-sig also accepts a UTF-8 byte-order mark at the start of a file.
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if row[0].lstrip().startswith("#"):
                continue

            location = f"{csv_path}:{reader.line_num}"
            try:
                record = parse_camera_row(row, image_dir)
            except ValueError as error:
                raise ValueError(f"{location}: {error}") from error

            if not record.image_path.is_file():
                raise FileNotFoundError(
                    f"{location}: image file not found: {record.image_path}"
                )

            if records:
                previous = records[-1]
                if record.timestamp_ns <= previous.timestamp_ns:
                    raise ValueError(
                        f"{location}: timestamps must be strictly increasing"
                    )
            records.append(record)

    if not records:
        raise ValueError(f"No camera records found in {csv_path}")
    return records


def load_grayscale(record: CameraRecord) -> np.ndarray:
    """Decode one camera image when requested.

    Returns:
        A uint8 array shaped (height, width), with intensities from 0 to 255.
        Access a pixel as image[v, u]: row v, column u. Pixels are returned
        without undistortion or geometric transformation.

    Raises:
        FileNotFoundError: If the image path is no longer a file.
        ValueError: If OpenCV cannot decode the image.
    """
    if not record.image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {record.image_path}")

    image = cv2.imread(str(record.image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode image: {record.image_path}")

    return image


def _read_cam0_camera_yaml(sequence_dir: str | Path) -> tuple[Path, dict]:
    """Read the camera YAML and validate shared sensor/model identifiers."""
    sequence_dir = Path(sequence_dir).expanduser().resolve()
    yaml_path = sequence_dir / "mav0" / "cam0" / "sensor.yaml"
    with yaml_path.open(encoding="utf-8-sig") as stream:
        try:
            data = yaml.safe_load(stream)
        except yaml.YAMLError as error:
            raise ValueError(f"{yaml_path}: invalid YAML") from error

    if not isinstance(data, dict):
        raise ValueError(f"{yaml_path}: expected a YAML mapping")
    if data.get("sensor_type") != "camera":
        raise ValueError(f"{yaml_path}: expected sensor_type 'camera'")
    if data.get("camera_model") != "pinhole":
        raise ValueError(f"{yaml_path}: expected camera_model 'pinhole'")
    return yaml_path, data


def read_cam0_intrinsics(sequence_dir: str | Path) -> PinholeIntrinsics:
    """Load pinhole intrinsics and image resolution from cam0/sensor.yaml.

    The sequence directory must contain mav0/. EuRoC stores resolution as
    [width, height] and intrinsics as [fx, fy, cx, cy]. Only these parameters
    and their sensor/camera model identifiers are consumed by this function.
    Distortion and camera-to-body extrinsics are separate calibration fields.

    Raises:
        FileNotFoundError: If sensor.yaml is missing.
        ValueError: If YAML, model identifiers, dimensions, or intrinsics
            are malformed or unsupported.
    """
    yaml_path, data = _read_cam0_camera_yaml(sequence_dir)
    for key, count in (("resolution", 2), ("intrinsics", 4)):
        values = data.get(key)
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(f"{yaml_path}: {key} must contain exactly {count} values")

    width, height = data["resolution"]
    fx, fy, cx, cy = data["intrinsics"]
    try:
        return PinholeIntrinsics(
            width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy
        )
    except ValueError as error:
        raise ValueError(f"{yaml_path}: {error}") from error


def read_cam0_distortion(sequence_dir: str | Path) -> RadTanDistortion:
    """Read EuRoC's four-parameter radial-tangential camera distortion.

    The YAML model must be 'radial-tangential' and the coefficient list must
    contain exactly [k1, k2, p1, p2]. Other models and coefficient counts are
    rejected explicitly; missing values are never replaced with zeros.

    Raises:
        FileNotFoundError: If sensor.yaml is missing.
        ValueError: If YAML, model identifiers, or coefficients are invalid.
    """
    yaml_path, data = _read_cam0_camera_yaml(sequence_dir)
    if data.get("distortion_model") != "radial-tangential":
        raise ValueError(f"{yaml_path}: expected distortion_model 'radial-tangential'")
    values = data.get("distortion_coefficients")
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(f"{yaml_path}: distortion_coefficients must contain exactly 4 values")

    k1, k2, p1, p2 = values
    try:
        return RadTanDistortion(k1=k1, k2=k2, p1=p1, p2=p2)
    except ValueError as error:
        raise ValueError(f"{yaml_path}: {error}") from error
