# Development image for monocular-vio: ROS 2 Jazzy + GTSAM 4.3 + Python tooling.
#
# Stages:
#   gtsam  GTSAM 4.3 built from source into /usr/local (same install path and
#          gtsam_unstable option as the thesis workspace). Not the thesis'
#          4.2.0: its IncrementalFixedLagSmoother corrupts its state when
#          landmarks leave the window (docs/concepts.md §18), fixed in 4.3.
#          Other images, for example px4-ros2-autonomy, can reuse it with
#          COPY --from=<this image> /usr/local /usr/local.
#   dev    gtsam + C++ test/binding tools + a Python venv with this repo's
#          locked dependencies. The repo itself is mounted at runtime.
#
# Build from the repository root:
#   docker compose -f docker/compose.yaml build

ARG ROS_DISTRO=jazzy
ARG BASE_IMAGE=osrf/ros:${ROS_DISTRO}-desktop
# One compile job per core can run out of memory; raise on a bigger machine.
ARG BUILD_JOBS=4
ARG GTSAM_REF=4.3.0


# ============================================================================
# Stage 1: GTSAM
# ============================================================================
FROM ${BASE_IMAGE} AS gtsam
SHELL ["/bin/bash", "-c"]
ARG BUILD_JOBS
ARG GTSAM_REF
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake \
        g++ \
        git \
        libboost-all-dev \
        libeigen3-dev \
        libtbb-dev \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*

# System Eigen: GTSAM and our code must use the same Eigen, or objects passed
# between them can crash on memory alignment. MARCH_NATIVE=OFF for the same
# reason (and so the image runs on other CPUs). Tests, examples and the
# Python wrapper are not needed and only cost build time.
RUN git clone --depth 1 --branch ${GTSAM_REF} https://github.com/borglab/gtsam.git /tmp/gtsam && \
    cmake -S /tmp/gtsam -B /tmp/gtsam/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DGTSAM_BUILD_UNSTABLE=ON \
        -DGTSAM_USE_SYSTEM_EIGEN=ON \
        -DGTSAM_WITH_TBB=ON \
        -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
        -DGTSAM_BUILD_TESTS=OFF \
        -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
        -DGTSAM_BUILD_TIMING_ALWAYS=OFF \
        -DGTSAM_BUILD_PYTHON=OFF \
        -DGTSAM_INSTALL_MATLAB_TOOLBOX=OFF && \
    cmake --build /tmp/gtsam/build --parallel ${BUILD_JOBS} && \
    cmake --install /tmp/gtsam/build && \
    ldconfig && \
    rm -rf /tmp/gtsam


# ============================================================================
# Stage 2: development environment
# ============================================================================
FROM gtsam AS dev
SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
        gdb \
        libgtest-dev \
        pybind11-dev \
        python3-pip \
        python3-pybind11 \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Locked third-party Python dependencies. The project package is not
# installed: a .pth file puts the mounted repo's src/ on the import path,
# which behaves like an editable install without writing into the repo.
COPY requirements-lock.txt /tmp/requirements-lock.txt
RUN python3 -m venv --system-site-packages /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir -c /tmp/requirements-lock.txt \
        numpy opencv-python PyYAML pytest && \
    echo /ws/src/monocular-vio/src > \
        "$(/opt/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/monocular_vio_src.pth"
# pybind11 for our module comes from pip (3.1), not apt: Ubuntu's 2.11 predates
# NumPy 2 and its NumPy/Eigen conversions segfault with the venv's NumPy 2.x
# (lesson 8.4). gtsam_vio's CMake requires >= 2.12 and asks the venv for it.
RUN /opt/venv/bin/pip install --no-cache-dir pybind11==3.1.0
# ROS's launch_testing pytest plugin is visible through the system site
# packages and is incompatible with pytest 9; we use no pytest plugins.
ENV PATH=/opt/venv/bin:${PATH} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

# colcon output lives in named volumes mounted here; make them writable for
# the non-root user the compose file runs as.
RUN mkdir -p /ws/build /ws/install /ws/log /tmp/home && \
    chmod 777 /ws/build /ws/install /ws/log /tmp/home

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
WORKDIR /ws/src/monocular-vio
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
