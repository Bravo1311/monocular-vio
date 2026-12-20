# Monocular Visual-Inertial SLAM

An incremental Python implementation, beginning with EuRoC dataset inspection.
Current checkpoint: Lesson 4 forward pyramidal LK validated on one image pair.
Lesson 3 Shi-Tomasi detection and its spacing experiment are complete.
Lesson 2 intrinsics, distortion parameters, and image undistortion are complete.
Lesson 1 environment, index loading, and grayscale decoding are complete.

## Repository layout

```text
monocular-vio/
├── pyproject.toml          # Package metadata and dependency declarations
├── requirements.txt       # Editable development install shortcut
├── requirements-lock.txt  # Verified third-party dependency versions
├── examples/
│   ├── detect_euroc.py
│   ├── inspect_euroc.py
│   ├── track_euroc.py
│   └── undistort_euroc.py
├── tests/
│   ├── test_camera_distortion.py
│   ├── test_camera_intrinsics.py
│   ├── test_camera_undistortion.py
│   ├── test_euroc.py
│   ├── test_euroc_index.py
│   ├── test_euroc_image.py
│   ├── test_features.py
│   └── test_tracking.py
└── src/
    └── monocular_vio/
        ├── __init__.py
        ├── camera.py
        ├── features.py
        ├── tracking.py
        └── datasets/
            ├── __init__.py
            └── euroc.py
```

The repository is named `monocular-vio`; its Python import is `monocular_vio`.
The camera-index reader, on-demand grayscale decoder, and synthetic tests
are implemented. Camera calibration is introduced in Lesson 2.

## Development environment

Run from the repository root with Python 3.12:

```bash
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH PYTHONHOME
python -m pip install -c requirements-lock.txt -r requirements.txt
python -m pip check
python -c "import monocular_vio; print(monocular_vio.__file__)"
```

A ROS setup script can populate `PYTHONPATH` even inside a virtual environment.
Clearing it in the estimator terminal keeps ROS packages out of Python's import
search path. This does not change shell startup files or other terminals.

The editable install imports code directly from `src/`. Python source edits do
not require reinstallation; changes to package metadata or dependencies do.

`pyproject.toml` declares runtime dependencies. The `dev` extra adds pytest.
`requirements-lock.txt` records the third-party versions verified on Ubuntu
24.04 with Python 3.12; it is not a cross-platform, hash-verified build lock.
The local package itself is installed from this checkout.

Keep virtual environments, editor databases, datasets, and generated outputs
out of version control. The dataset location will be configured explicitly.

## Docker development environment

The C++ backend uses GTSAM 4.3 with the same options as the thesis workspace
(`gtsam_unstable` enabled, installed to `/usr/local`). Not the thesis' 4.2.0:
its fixed-lag smoother corrupts its state when landmarks leave the window
(docs/concepts.md §18). It is built
inside a Docker image based on `osrf/ros:jazzy-desktop`, the same base as the
PX4 autonomy image, so the two can later share one GTSAM build.

```bash
docker compose -f docker/compose.yaml build      # first time ~5 min, then cached
docker compose -f docker/compose.yaml up -d
docker compose -f docker/compose.yaml exec dev bash
# inside the container:
python -m pytest -q
python examples/live_vo.py --sequence /data/euroc/MH_01_easy --headless --trajectory /ws/build/run.csv
```

- The repository is mounted live at `/ws/src/monocular-vio`: edit on the host,
  run inside. Git stays on the host.
- EuRoC is mounted read-only at `/data/euroc` (override with `EUROC_DIR`).
- The C++ backend is the ament package `gtsam_vio`, built with colcon. Output
  goes to named volumes at `/ws/build`, `/ws/install` and `/ws/log`:

  ```bash
  cd /ws && colcon build --packages-select gtsam_vio --cmake-args -G Ninja
  ctest --test-dir /ws/build/gtsam_vio --output-on-failure   # or: colcon test + colcon test-result --verbose
  ```

- Architecture and component design: `docs/architecture.md`.
- The container runs as UID/GID 1000 (override with `HOST_UID`/`HOST_GID`), so
  files it creates in the repo belong to you.
- For OpenCV windows, allow local X clients once per session: `xhost +local:`.

## Camera index inspection

From the repository root, run:

```bash
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python examples/inspect_euroc.py /mnt/ubuntu-data/datasets/euroc/MH_01_easy
```

The argument is the sequence folder containing `mav0/`. Keep the dataset outside
Git; pass a different path if it is stored elsewhere. The reader uses only
`cam0/data.csv` and checks the referenced image files. It preserves CSV order,
rejects non-increasing timestamps, and returns absolute image paths.

On MH_01_easy, validation found 3,682 camera records spanning 184.049999872 s,
with all referenced image files present and a mean frame rate of 20 Hz.
The report reads metadata without decoding image pixels or using ground truth.

Run the synthetic loader tests with:

```bash
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python -m pytest -q tests
```

## Image loading and Lesson 1 validation

The loader has two separate operations:

```python
from monocular_vio.datasets.euroc import load_grayscale, read_cam0_index

records = read_cam0_index("/mnt/ubuntu-data/datasets/euroc/MH_01_easy")
record = records[0]
image = load_grayscale(record)
```

`records` contains timestamps and paths. Each call to `load_grayscale` decodes
one image and returns its pixels. The loader does not retain decoded images.
A missing file raises `FileNotFoundError`; failed decoding raises `ValueError`.

To check all images and save the first raw grayscale frame:

```bash
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python examples/inspect_euroc.py \
  /mnt/ubuntu-data/datasets/euroc/MH_01_easy \
  --check-images \
  --preview /mnt/ubuntu-data/datasets/euroc/inspection/MH_01_easy_cam0_first.png
```

Validated results: all 18 synthetic tests pass, and all 3,682 real cam0 images
decode with shape `(480, 752)` and dtype `uint8`. The image check processes the
sequence one frame at a time without retaining a list of pixel arrays.

Conventions established in Lesson 1:

- Timestamps remain integer nanoseconds in the dataset clock. Compute relative
  seconds as `(timestamp_ns - reference_ns) * 1e-9`.
- Pixel coordinates are `(u, v)`, with u rightward and v downward from the
  top-left origin. NumPy indexing is `image[v, u]` and shape is `(height, width)`.
- Intensities remain uint8 values in the range 0–255.
- `load_grayscale` returns raw distorted images. `undistort_image` creates
  a separate corrected image with the same K and a zero-distortion model.
- Ground truth is not an input to either loader operation or the inspection tool.

## Lesson 2 checkpoint: pinhole intrinsics

`PinholeIntrinsics` in `camera.py` stores width, height, fx, fy, cx, and cy.
Its `K` property constructs a fresh float64 matrix:

```text
[fx,  0, cx]
[ 0, fy, cy]
[ 0,  0,  1]
```

The EuRoC adapter reads `mav0/cam0/sensor.yaml` using `yaml.safe_load`:

```python
from monocular_vio.datasets.euroc import read_cam0_intrinsics

intrinsics = read_cam0_intrinsics("/mnt/ubuntu-data/datasets/euroc/MH_01_easy")
print(intrinsics.width, intrinsics.height)
print(intrinsics.K)
```

Resolution is `[width, height]`; NumPy image shape is `(height, width)`.
The intrinsic order is `[fx, fy, cx, cy]`, all in pixels. The camera frame uses
x right, y down, z forward. Ideal projection is u = fx * X/Z + cx,
v = fy * Y/Z + cy. Raw distorted image points require distortion handling.

The loader checks the sensor/camera model identifiers, positive integer image
sizes, positive focal lengths, and finite numeric intrinsic parameters. It
reports malformed YAML and missing files rather than substituting defaults.

Validated: all 38 tests pass, and MH_01_easy calibration reports width 752,
height 480, matching the first image. Its intrinsic matrix is:

```text
[458.654,   0.000, 367.215]
[  0.000, 457.296, 248.375]
[  0.000,   0.000,   1.000]
```

The intrinsics reader consumes the pinhole parameters and resolution only.
Distortion coefficients are loaded separately by `read_cam0_distortion`.
Camera-to-body extrinsics will be introduced in a subsequent component.
Image pixels are unchanged by these calibration readers.

## Lesson 2 checkpoint: radial-tangential distortion parameters

`RadTanDistortion` in `camera.py` stores four dimensionless parameters:
`k1`, `k2` (radial) and `p1`, `p2` (tangential). Its `coefficients` property
returns a fresh float64 vector in OpenCV order: `[k1, k2, p1, p2]`.
Coefficients apply to normalized camera coordinates. Zero and negative values
are valid; booleans, strings, NaN, and infinity are rejected.

```python
from monocular_vio.datasets.euroc import read_cam0_distortion

distortion = read_cam0_distortion("/mnt/ubuntu-data/datasets/euroc/MH_01_easy")
D = distortion.coefficients
print(D)
```

The reader requires `distortion_model: radial-tangential` and exactly four
coefficients. Missing or unsupported calibration is rejected rather than
replaced with zero distortion. Both calibration readers share a private YAML
helper that validates sensor and camera model identifiers.

MH_01_easy returns:

```text
k1 = -0.28340811
k2 =  0.07395907
p1 =  0.00019359
p2 =  0.0000176187114
```

Validated: all 52 tests pass, and the real cam0 calibration loads successfully
through both readers. These readers load parameters only; image correction is handled by
`undistort_image` below. Point undistortion will be introduced separately.

## Lesson 2 checkpoint: single-image undistortion

`undistort_image` in `camera.py` accepts a raw 2D uint8 image, its
`PinholeIntrinsics`, and `RadTanDistortion`. Its dimensions must match the
calibrated image size. The operation returns a separate image with the same
shape and dtype; the input pixels are unchanged.

```python
from monocular_vio.camera import undistort_image

corrected = undistort_image(raw, intrinsics, distortion)
```

The critical operation is:

```python
K = intrinsics.K
corrected = cv2.undistort(raw, K, distortion.coefficients, newCameraMatrix=K)
```

For each ideal output pixel, OpenCV obtains normalized coordinates using
K inverse, applies the radial-tangential model to find its raw-image location,
and samples intensity using bilinear interpolation. This output-to-source
mapping fills the output grid. Locations outside the source receive zero.

The input model is `(K, D)` and the output model is `(K, zero distortion)`.
The camera orientation and pixel indexing convention are unchanged. Keeping
K and dimensions fixed can still change the visible field of view. Pair
corrected pixels with the same K and zero distortion in later geometry;
applying the original D again would correct distortion twice.

Reproduce the first-frame comparison from the repository root:

```bash
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python examples/undistort_euroc.py \
  /mnt/ubuntu-data/datasets/euroc/MH_01_easy \
  --frame-index 0 \
  --output-dir /mnt/ubuntu-data/datasets/euroc/inspection/undistortion
```

This writes `raw.png` and `undistorted.png` outside Git. A different frame can
be selected with `--frame-index`.

Validated: all 59 tests pass. Tests include zero-distortion identity, raw-input
preservation, independently calculated radial and tangential sample locations,
and rejection of mismatched resolution or non-grayscale/non-uint8 input. The
first real cam0 frame produces a corrected `(480, 752)` uint8 image with the
original K. This validation does not use ground truth.

## Lesson 3 checkpoint: Shi-Tomasi corner detection

`detect_shi_tomasi` in `features.py` detects corners in one image and returns
float32 coordinates with shape `(N, 2)`. Each row is `(u, v)`; a blank image
returns an empty `(0, 2)` array. The example detects on the undistorted image,
so its points use the original K and a zero-distortion model.

Shi-Tomasi scores each patch using the smaller eigenvalue of its image-gradient
matrix. Both image directions must contain intensity variation for a strong
corner. The exposed parameters are:

- `max_corners`: maximum number of returned points (default 300).
- `quality_level`: threshold relative to the strongest corner score (0.01).
- `min_distance`: minimum separation between detected points in pixels (15).
- `block_size`: window size for the gradient matrix (7).

The OpenCV call uses named arguments. Its fifth positional argument is the
optional corners output, not `blockSize`. A regression test verifies that a
non-default integration window affects detection on a synthetic rectangle.

Run the first-frame baseline from the repository root:

```bash
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python examples/detect_euroc.py \
  /mnt/ubuntu-data/datasets/euroc/MH_01_easy \
  --min-distance 15 \
  --output-dir /mnt/ubuntu-data/datasets/euroc/inspection/shi_tomasi_min15
```

This produces `corners.png`, float32 coordinates in `points.npy`, and
`detection.json` with the frame timestamp, parameters, and camera model.
Coordinates are rounded only when drawing the preview. Outputs stay outside
Git. The example uses only image measurements and calibration.

Validated: all 68 tests pass. On MH_01_easy frame 0, the baseline returns
300 points, all within image bounds and at least 15 pixels apart. This is
single-frame detection; temporal associations and persistent IDs are introduced
with tracking.

Exercise: repeat with `--min-distance 30` and an output directory ending in
`shi_tomasi_min30`. Keep other parameters and the frame index unchanged.
Compare the printed point count and the two overlays before moving to tracking.

### Minimum-distance experiment result

On MH_01_easy frame 0, with max_corners=300, quality_level=0.01, and block_size=7:

| min_distance [pixels] | Detected corners |
| --- | --- |
| 15 | 300 |
| 30 | 194 |

Both saved point sets satisfy their spacing constraints. The frame and other
parameters are identical. Increasing spacing gives a sparser selection while
leaving the corner-score threshold unchanged. Minimum spacing does not enforce
uniform coverage. The 15-pixel run reaches the 300-point budget, so its count
alone does not reveal the total number of eligible candidates.

## Lesson 4 checkpoint: forward pyramidal Lucas-Kanade

`track_lk` in `tracking.py` takes equal-size grayscale uint8 images and a
float32 `(N, 2)` array of previous-frame points. It returns next-frame
candidates shaped `(N, 2)` and a Boolean LK status vector shaped `(N,)`.
Every row is retained in input order; rows whose status is false must not
be used as image measurements.

LK minimizes the patch intensity mismatch under a 2D translation. Linearized
image gradients provide a local update; the pyramid estimates motion at coarse
scales before refining at finer scales. Defaults are a 21x21 window, maxLevel=3
(up to levels 0 through 3), and termination at 30 iterations or a displacement
update smaller than 0.01 pixels. Both images in the example are undistorted
with the same K and zero-distortion model.

Reproduce the two-frame baseline:

```bash
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python examples/track_euroc.py \
  /mnt/ubuntu-data/datasets/euroc/MH_01_easy \
  --frame-index 0 --frame-step 1 \
  --output-dir /mnt/ubuntu-data/datasets/euroc/inspection/lk_0_1
```

The example detects in the first frame and tracks those same points into the
second. It writes:

- `flow.png`: red starts, green ends, and yellow displacement segments drawn
  on the second image. Coordinates are rounded only for drawing.
- `tracks.npz`: all previous_points, next_points, lk_success, and drawable arrays.
- `tracking.json`: indices, exact timestamps, parameters, counts, and camera model.

The drawable mask combines LK success with finite, in-image endpoint checks.
It is a visualization filter, not correspondence-quality verification. Use the
same mask on both point arrays to retain their row correspondence.

Validated: all 82 tests pass. Tests cover a known synthetic translation of
(du,dv)=(3,-2) pixels, zero motion, textureless failure, empty and single-point
inputs, noncontiguous point arrays, and invalid input rejection. The synthetic
shift is a test oracle only; it is not supplied as an initial motion estimate.

The real frame-0-to-frame-1 run reports:

| Quantity | Result |
| --- | --- |
| Time interval | 0.049999872 s |
| Detected input points | 300 |
| LK solver successes | 299 |
| Finite in-image successful endpoints | 294 |
| Median displacement of drawable tracks | 3.5388 pixels |

Five successful LK endpoints lie outside the image. LK status alone does not
verify a correspondence. These results validate execution and data handling;
real tracking accuracy has not been measured. Forward-backward consistency,
persistent IDs, and sequence-level track management are subsequent components.
The example uses camera measurements and calibration, without ground truth.

Exercise: load `tracks.npz` and use `drawable` to select two aligned `(294, 2)`
point arrays. Compute their displacement vectors without changing their order.

The worked exercise is available as an import-safe command-line example:

```bash
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python examples/displacement_test.py \
  /mnt/ubuntu-data/datasets/euroc/inspection/lk_0_1/tracks.npz
```

It applies the same mask to both arrays before subtracting them, producing
294 displacement vectors for the saved baseline. The data path is supplied
at runtime rather than hardcoded into the example.


## Live monocular visual odometry (v0.1)

The visual frontend now feeds the incremental estimator in `vo.py`.
The first accepted image pair initializes the world frame and unit baseline
using essential matrix recovery and triangulation with depth, parallax, and
reprojection checks. Subsequently PnP RANSAC and pose-only LM refinement
estimate the world-to-camera pose from active 3D landmarks. Unmapped tracks
are anchored at successfully estimated poses, then triangulated when they
have enough parallax. Those landmarks inherit the initial monocular scale.
The plotted camera center in this world frame is -R.T @ t.

Run the webcam demo from the repository root:

```bash
python examples/live_vo.py --camera 0
```

Move the camera sideways slowly while viewing a static textured scene to
initialize. Keep overlapping features visible. The viewer shows green mapped
features, orange unmapped tracks, and X-Z and X-Y views of the trajectory.
Press R to reset initialization (a new coordinate frame and scale) or Q/Esc
to exit. The estimator reports lost tracking when pose estimation fails.

The default webcam camera matrix is approximate (fx = fy = max(width, height),
principal point at the image center, zero distortion). For calibrated operation,
pass `--calibration /path/to/camera.yaml`. The YAML must contain the actual
capture `resolution: [width, height]`, `intrinsics: [fx, fy, cx, cy]`, and
`distortion_coefficients: [k1, k2, p1, p2]`. The example accepts pinhole and
radial-tangential models. It undistorts the images with the supplied calibration.

For a reproducible calibrated EuRoC run:

```bash
python examples/live_vo.py \
  --sequence /mnt/ubuntu-data/datasets/euroc/MH_01_easy \
  --max-corners 300 --frames 300 --headless \
  --trajectory /mnt/ubuntu-data/datasets/euroc/inspection/vo_300/trajectory.csv
```

Remove --headless for the viewer. The optional CSV records the world-frame
camera center of each successfully estimated pose, and a status for frames
without a pose. Segment IDs distinguish manually reset trajectories.

Validation: 144 tests pass, including known synthetic PnP motion with outliers
and a sequence in which the estimator continues after all initial landmarks
are dropped. The first 300 EuRoC images produce 297 estimates following three
initialization frames. Ground truth is not used. Trajectory accuracy has not
yet been benchmarked. Scale is arbitrary and can drift; the current estimator
has a small active map and no bundle adjustment, loop closure, or IMU fusion.


### Phone camera over Wi-Fi

Connect the phone and computer to the same Wi-Fi network. Start a phone IP
camera app that exposes a direct HTTP/MJPEG or RTSP video URL, then run:

```bash
python examples/phone_vo.py "http://PHONE_IP:PORT/video"
```

Replace the example address with the actual stream URL displayed by the app.
A browser dashboard or HLS/WebRTC page may require a different direct video
endpoint. RTSP URLs can also be supplied directly. Start with a moderate
resolution (such as 640x480 or 720p) and move the phone gently.

The phone script shares the same estimator, trajectory viewer and keyboard
controls as the webcam demo. Pass `--calibration /path/to/phone_camera.yaml`
for intrinsics matching the streamed resolution and lens. Without one, the
viewer explicitly labels its assumed pinhole calibration as approximate.
Connection and frame-read timeouts are five seconds. If the stream disconnects,
restart the example.

A local MJPEG stream of calibrated EuRoC images was used to verify this
entry point: 30 frames decoded, with 27 estimated poses after initialization.
Actual phone-stream behavior depends on the selected app and network.
