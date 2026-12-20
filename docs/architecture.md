# Architecture

How the monocular VIO / SLAM system is divided into components, what each one
owns, and how data flows between them. Layout and C++ conventions follow the
thesis workspace (`gnss_fusion_ws`, package `gtsam_fusion`).

## Layers

```
 INPUT ADAPTERS (Python)    EuRoC reader | live camera / phone | later: ROS 2 topics
        │ every frame (20 Hz): timestamp + image (+ later IMU samples)
        ▼
 FRONTEND (Python, src/monocular_vio)
        undistort → FeatureTracker → MonocularVO
                    (KLT + IDs)      bootstrap (E, triangulation)
                                     per-frame pose (PnP on the local map)
                                     new landmarks (triangulation)
                                     keyframe decision
        │ every frame: fast pose            │ per keyframe (~2-3 Hz): KeyframePacket
        │                                   ▼
        │                 BACKEND (C++, gtsam_vio / vio_core, GTSAM 4.2.0)
        │                       VioCore
        │                         LandmarkManager   landmarks enter the graph after
        │                                           ≥2 keyframes observe them
        │                         graph building    X(k) poses, L(j) points,
        │                                           projection factors (Huber), gauge priors
        │                         estimator         ISAM2 → IncrementalFixedLagSmoother
        │                         outlier removal   drop factors with large reprojection error
        │                         pose_conversions  frontend pose ↔ Pose3
        │                                   │ BackendResult
        └───────────── corrected map + re-anchored pose ◄┘

 OFFLINE TOOLS (Python): examples/evaluate_trajectory.py, examples/keyframe_stats.py
```

## Responsibilities

| Component | Owns | Doesn't do |
|---|---|---|
| Input adapters | turning a source into timestamped images / IMU samples | any estimation |
| Frontend | tracking, per-frame pose, keyframe selection, initial landmark triangulation | correcting past poses |
| Backend (`VioCore`) | the optimized state: keyframe poses and landmarks | per-frame tracking |
| Offline tools | evaluation against ground truth | anything online |

The backend owns the optimized map. The frontend keeps a working copy for PnP,
which is refreshed after every backend update.

## Interfaces

**Frontend → backend: `KeyframePacket`** (one per keyframe)

| Field | Content | Used as |
|---|---|---|
| `keyframe_id`, `timestamp_ns` | identity and time | key `X(k)`, later the IMU interval |
| `pose_guess` | `R, t` world → camera (from PnP) | initial value of `X(k)` |
| `observations` | `(landmark_id, u, v)` | one projection factor each |
| ~~`landmark_guesses`~~ | dropped (lesson 8.1): the backend's `LandmarkManager` triangulates new tracks itself, from optimized keyframe poses rather than the frontend's drifting PnP poses | — |

**Backend → frontend: `BackendResult`**

| Field | Content |
|---|---|
| `keyframe_poses` | optimized `keyframe_id → (R, t)` |
| `landmarks` | optimized `landmark_id → (x, y, z)` |
| `removed` | landmark IDs rejected as outliers |

The frontend replaces its landmark positions with the optimized ones. Its
current pose is re-anchored: the motion since the last keyframe
(`Pose.relative_to`) is applied on top of the optimized keyframe pose. Without
this feedback, PnP would keep drifting against the old map.

**Python ↔ C++:** a pybind11 module exposes `VioCore` with NumPy arrays at the
boundary. A thin Python wrapper converts `Keyframe` objects into those arrays.
All poses cross the boundary in the frontend convention (world → camera) and
are converted in one place (`pose_conversions.hpp`, docs/concepts.md §3).

## Design decisions

| Decision | Choice now | Later |
|---|---|---|
| Backend timing | synchronous: wait for the backend at each keyframe (deterministic, easy to test) | asynchronous thread, same interface |
| Landmarks | explicit `L(j)` variables | smart projection factors as an experiment |
| Estimator | `ISAM2` (growing graph) | `IncrementalFixedLagSmoother` (bounded; needed for VIO) |
| Frontend language | Python (25 fps on EuRoC, faster than real time) | port hot spots to C++ only if needed |
| Map ownership | backend owns, frontend caches | unchanged |

## Repository layout

```
monocular-vio/                     (inside px4_ros2_ws/src; colcon finds the packages)
├── src/monocular_vio/             Python frontend, evaluation, datasets
├── tests/                         Python tests (pytest)
├── examples/                      runnable scripts (live VO, evaluation, statistics)
├── gtsam_vio/                     ament_cmake package: C++ backend (like gtsam_fusion)
│   ├── include/gtsam_vio/
│   │   ├── types.hpp              symbol shorthands (X, L), plain data structs
│   │   ├── vio_params.hpp         VioConstants (static constexpr kName)
│   │   ├── pose_conversions.hpp   frontend pose ↔ Pose3
│   │   ├── (landmark_manager.hpp, vio_core.hpp, ... added by the lessons)
│   │   └── factors/               header-only custom factors
│   ├── src/                       implementations
│   └── test/                      GoogleTest unit tests
├── docker/                        dev image (ROS 2 Jazzy + GTSAM 4.2.0), compose file
└── docs/                          concepts.md, architecture.md
```

Later packages, following the thesis split: a node package wrapping `VioCore`
in a ROS 2 node (like `gtsam_fusion_node_v4`), an interfaces package if custom
messages are needed, and a bringup package with launch and config files.

## C++ conventions (from the thesis)

- `/** @file ... @brief ... */` header blocks, `#pragma once`, Doxygen comments
  with units (`///< ... [m]`).
- Namespace = package name (`gtsam_vio`), contents indented 2 spaces, Allman braces.
- Classes `CamelCase`, methods `camelCase`, members `snake_case_`, constants `kCamelCase`.
- Key generators in `types.hpp`: `X` keyframe poses (`Pose3`, camera → world),
  `L` landmarks (`Point3`). Later, following the thesis: `V` velocities, `B` IMU biases.
- C++17, `-Wall -Wextra -Wpedantic`. Link `gtsam gtsam_unstable Eigen3::Eigen`.
- The core library (`vio_core`) has zero ROS dependencies.
- One deliberate difference from the thesis: tests use `ament_cmake_gtest`, so
  `colcon test` runs them, instead of plain test executables.

## How SOTA systems split the work

- **PTAM:** tracking thread (every frame) + mapping thread (keyframe BA). The
  origin of the frontend/backend split.
- **ORB-SLAM 1/2/3:** Tracking, Local Mapping and Loop Closing threads. Our
  frontend ≈ Tracking, our backend ≈ Local Mapping, lesson 12 ≈ Loop Closing.
- **VINS-Mono:** separate ROS nodes for feature tracking, the sliding-window
  estimator and the pose graph. This is the shape we take as ROS 2 nodes.
- **Kimera-VIO:** modular pipeline with thread-safe queues and a GTSAM backend
  (fixed-lag smoother, smart factors). The target for the asynchronous version.
- **DROID-SLAM:** frontend with local differentiable BA and backend with global
  BA, on the GPU.
