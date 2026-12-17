# Monocular Visual-Inertial SLAM

An incremental Python implementation, beginning with EuRoC dataset inspection.
Current checkpoint: Lesson 1 complete — environment, camera-index loading,
and on-demand grayscale decoding validated on MH_01_easy.

## Repository layout

```text
monocular-vio/
├── pyproject.toml          # Package metadata and dependency declarations
├── requirements.txt       # Editable development install shortcut
├── requirements-lock.txt  # Verified third-party dependency versions
├── examples/
│   └── inspect_euroc.py
├── tests/
│   ├── test_euroc.py
│   ├── test_euroc_index.py
│   └── test_euroc_image.py
└── src/
    └── monocular_vio/
        ├── __init__.py
        └── datasets/
            ├── __init__.py
            └── euroc.py
```

The repository is named `monocular-vio`; its Python import is `monocular_vio`.
The camera-index reader, on-demand grayscale decoder, and synthetic tests
are implemented. Camera calibration is the next lesson.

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
- Images retain their original lens distortion; calibration is introduced next.
- Ground truth is not an input to either loader operation or the inspection tool.
