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


@dataclass(frozen=True)
class GroundTruth:
    """Body (IMU) poses in the motion-capture world frame, one row per sample.

    timestamps_ns: int64 (N,), strictly increasing, in the same clock as cam0.
    p_WB: float64 (N, 3), body origin expressed in the world frame [m].
    q_WB: float64 (N, 4), unit quaternions (w, x, y, z) rotating body-frame
        vectors into the world frame: v_W = R(q_WB) @ v_B.
    """

    timestamps_ns: np.ndarray
    p_WB: np.ndarray
    q_WB: np.ndarray


def read_groundtruth(sequence_dir: str | Path) -> GroundTruth:
    """Read state_groundtruth_estimate0/data.csv from an EuRoC sequence.

    Each data row has 17 columns: timestamp, position (3), quaternion
    (w, x, y, z), velocity (3), gyroscope bias (3), accelerometer bias (3).
    Only timestamp, position and orientation are returned here.

    The file stores quaternions rounded to six decimals, so their norms
    are not exactly one. Norms within 1e-3 of one are renormalized; larger
    deviations indicate a corrupted row and are rejected.

    Raises:
        FileNotFoundError: If the CSV is missing.
        ValueError: If a row is malformed, the file has no data rows,
            timestamps are not strictly increasing, or a quaternion is
            not close to unit length.
    """
    sequence_dir = Path(sequence_dir).expanduser().resolve()
    csv_path = sequence_dir / "mav0" / "state_groundtruth_estimate0" / "data.csv"
    timestamps: list[int] = []
    poses: list[list[float]] = []

    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if row[0].lstrip().startswith("#"):
                continue

            location = f"{csv_path}:{reader.line_num}"
            if len(row) != 17:
                raise ValueError(f"{location}: expected 17 columns, got {len(row)}")
            try:
                timestamp = int(row[0].strip())
                values = [float(field) for field in row[1:8]]
            except ValueError as error:
                raise ValueError(f"{location}: {error}") from error
            if not np.isfinite(values).all():
                raise ValueError(f"{location}: pose values must be finite")
            if timestamps and timestamp <= timestamps[-1]:
                raise ValueError(f"{location}: timestamps must be strictly increasing")
            if abs(np.linalg.norm(values[3:]) - 1.0) > 1e-3:
                raise ValueError(f"{location}: quaternion is not unit length")
            timestamps.append(timestamp)
            poses.append(values)

    if not timestamps:
        raise ValueError(f"No ground-truth rows found in {csv_path}")
    poses_array = np.array(poses, dtype=np.float64)
    q_WB = poses_array[:, 3:]
    return GroundTruth(
        timestamps_ns=np.array(timestamps, dtype=np.int64),
        p_WB=poses_array[:, :3],
        q_WB=q_WB / np.linalg.norm(q_WB, axis=1, keepdims=True),
    )


def read_cam0_extrinsics(sequence_dir: str | Path) -> np.ndarray:
    """Return T_BS from cam0/sensor.yaml: the camera pose in the body frame.

    The 4x4 float64 matrix maps camera-frame points into the body frame:
    [X_B; 1] = T_BS @ [X_S; 1]. Its last column holds the camera optical
    center expressed in body coordinates.

    Raises:
        FileNotFoundError: If sensor.yaml is missing.
        ValueError: If T_BS is missing, is not 4x4, has a last row other than
            [0, 0, 0, 1], or its rotation block is not a proper rotation.
    """
    yaml_path, data = _read_cam0_camera_yaml(sequence_dir)
    block = data.get("T_BS")
    if not isinstance(block, dict) or block.get("rows") != 4 or block.get("cols") != 4:
        raise ValueError(f"{yaml_path}: T_BS must be a 4x4 matrix block")
    values = block.get("data")
    if not isinstance(values, list) or len(values) != 16:
        raise ValueError(f"{yaml_path}: T_BS data must contain exactly 16 values")
    try:
        T_BS = np.array(values, dtype=np.float64).reshape(4, 4)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{yaml_path}: T_BS data must be numeric") from error
    if not np.isfinite(T_BS).all() or not np.array_equal(T_BS[3], [0, 0, 0, 1]):
        raise ValueError(f"{yaml_path}: T_BS must be finite with last row [0, 0, 0, 1]")
    R = T_BS[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-6 or np.linalg.det(R) <= 0:
        raise ValueError(f"{yaml_path}: T_BS rotation block is not a proper rotation")
    return T_BS


@dataclass(frozen=True)
class ImuData:
    """IMU samples in the IMU (body) frame, one row per sample (lesson 9.1).

    timestamps_ns: int64 (N,), strictly increasing, in the same clock as cam0.
    gyro: float64 (N, 3), angular velocity [rad/s].
    accel: float64 (N, 3), specific force [m/s^2]: at rest it reads +9.81 along
        the body's "up", because it measures the reaction to gravity.
    """

    timestamps_ns: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray

    def __len__(self) -> int:
        return len(self.timestamps_ns)


def read_imu(sequence_dir: str | Path) -> ImuData:
    """Read imu0/data.csv: timestamp, gyro x/y/z [rad/s], accel x/y/z [m/s^2].

    Raises:
        FileNotFoundError: If the CSV is missing.
        ValueError: If a row is malformed or not finite, the file has no data
            rows, or timestamps are not strictly increasing.
    """
    sequence_dir = Path(sequence_dir).expanduser().resolve()
    csv_path = sequence_dir / "mav0" / "imu0" / "data.csv"
    timestamps: list[int] = []
    samples: list[list[float]] = []

    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if row[0].lstrip().startswith("#"):
                continue

            location = f"{csv_path}:{reader.line_num}"
            if len(row) != 7:
                raise ValueError(f"{location}: expected 7 columns, got {len(row)}")
            try:
                timestamp = int(row[0].strip())
                values = [float(field) for field in row[1:]]
            except ValueError as error:
                raise ValueError(f"{location}: {error}") from error
            if not np.isfinite(values).all():
                raise ValueError(f"{location}: IMU values must be finite")
            if timestamps and timestamp <= timestamps[-1]:
                raise ValueError(f"{location}: timestamps must be strictly increasing")
            timestamps.append(timestamp)
            samples.append(values)

    if not timestamps:
        raise ValueError(f"No IMU rows found in {csv_path}")
    array = np.array(samples, dtype=np.float64)
    return ImuData(np.array(timestamps, dtype=np.int64), array[:, :3], array[:, 3:])


@dataclass(frozen=True)
class ImuNoise:
    """Continuous-time IMU noise from imu0/sensor.yaml (Kalibr convention).

    gyro_noise_density [rad/s/sqrt(Hz)] and accel_noise_density [m/s^2/sqrt(Hz)]:
        white measurement noise. GTSAM's PreintegrationParams takes their squares
        as gyroscopeCovariance / accelerometerCovariance (continuous time).
    gyro_random_walk [rad/s^2/sqrt(Hz)] and accel_random_walk [m/s^3/sqrt(Hz)]:
        how fast the biases wander; over a keyframe interval dt the bias changes
        with sigma = random_walk * sqrt(dt) (the bias BetweenFactor's noise).
    rate_hz: nominal sample rate.
    """

    gyro_noise_density: float
    gyro_random_walk: float
    accel_noise_density: float
    accel_random_walk: float
    rate_hz: float


def read_imu_noise(sequence_dir: str | Path) -> ImuNoise:
    """Read the IMU noise parameters from imu0/sensor.yaml.

    EuRoC defines the body frame as the IMU frame, so imu0's T_BS must be the
    identity; the camera's pose in that frame is read_cam0_extrinsics().

    Raises:
        FileNotFoundError: If sensor.yaml is missing.
        ValueError: If the file is not an IMU description, a parameter is missing
            or not a positive finite number, or T_BS is not the identity.
    """
    sequence_dir = Path(sequence_dir).expanduser().resolve()
    yaml_path = sequence_dir / "mav0" / "imu0" / "sensor.yaml"
    with yaml_path.open(encoding="utf-8-sig") as stream:
        try:
            data = yaml.safe_load(stream)
        except yaml.YAMLError as error:
            raise ValueError(f"{yaml_path}: invalid YAML") from error
    if not isinstance(data, dict) or data.get("sensor_type") != "imu":
        raise ValueError(f"{yaml_path}: expected sensor_type 'imu'")

    keys = ("gyroscope_noise_density", "gyroscope_random_walk",
            "accelerometer_noise_density", "accelerometer_random_walk", "rate_hz")
    values = []
    for key in keys:
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{yaml_path}: {key} must be a positive number")
        values.append(float(value))

    block = data.get("T_BS")
    T_BS = np.array(block.get("data", []) if isinstance(block, dict) else [], dtype=np.float64)
    if T_BS.size != 16 or not np.allclose(T_BS.reshape(4, 4), np.eye(4)):
        raise ValueError(f"{yaml_path}: expected T_BS = identity (body frame = IMU frame)")
    return ImuNoise(*values)


def imu_between(imu: ImuData, t0_ns: int, t1_ns: int) -> ImuData:
    """The samples needed to integrate the IMU from t0_ns to t1_ns.

    From the last sample at or before t0_ns to the last sample before t1_ns.
    Each sample holds until the next one (zero-order hold), so the first one
    covers [t0_ns, next sample) and the last one covers [its time, t1_ns).

    Raises:
        ValueError: If t0_ns >= t1_ns, or the IMU does not cover [t0_ns, t1_ns]
            (no sample at or before t0_ns, or none at or after t1_ns).
    """
    if t0_ns >= t1_ns:
        raise ValueError("Expected t0_ns < t1_ns")
    times = imu.timestamps_ns
    if times[0] > t0_ns or times[-1] < t1_ns:
        raise ValueError("IMU data does not cover the requested interval")
    first = int(np.searchsorted(times, t0_ns, side="right")) - 1   # last sample <= t0
    end = int(np.searchsorted(times, t1_ns, side="left"))          # first sample >= t1
    return ImuData(times[first:end], imu.gyro[first:end], imu.accel[first:end])
