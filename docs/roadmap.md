# Roadmap: lessons 7–12 (GTSAM backend → VIO → loop closure)

The backend is built one small lesson at a time. Each lesson: an explanation
with measured numbers, a short SOTA comparison, a scaffold with tests, the
core logic written by hand (`YOUR IMPLEMENTATION`), then a commit. Concepts
and gotchas go to [concepts.md](concepts.md), interfaces to
[architecture.md](architecture.md).

Status: ✅ done · 🔄 in progress · ⬜ planned. Baseline to beat: frontend-only
ATE **0.235 m** on EuRoC MH_01 (lesson 5, two segments, per-segment Sim(3)).

---

## 7. Bundle adjustment with GTSAM (package `gtsam_vio`, C++; GTSAM 4.2.0 until 8.2, then 4.3)

| # | Lesson | What gets written | Key result / test | Status |
|---|---|---|---|---|
| 7.1 | Pose conventions | `toGtsamPose` / `fromGtsamPose` (world→camera ↔ camera→world) | GTSAM projects to the same pixel as the frontend | ✅ `4dd3b55` |
| 7.2 | Incremental BA with ISAM2 | `initialize`, `addPose`, `refine`: projection factors, one insert per variable, one `update()` = one Gauss-Newton step | truth recovered to 0.1 mm; ISAM2 plateaus at the relinearization threshold (concepts §13) | ✅ `0e02c7f` |
| 7.3 | Gauge freedom | prior on X0 + `RangeFactor` on the bootstrap baseline: exactly 7 DOF | freezing X1 5.6 mm off → 19 cm error; 7-DOF anchor → 1.6 cm (§14) | ✅ `f22a13d` |
| 7.4 | Fixed-lag window (as in the thesis) | `IncrementalFixedLagSmoother`, `KeyTimestampMap`; landmark timestamp = last seen | 2 s window holds 10–11 poses; without refresh all landmarks die at 2.2 s (§15) | ✅ `29fbdfa` |
| 7.5 | Outliers | Huber pixel noise (`kHuberK = 1.345`), `findOutliers()` (χ² 2 DOF, 2.45 px) | Gaussian crashes at 1 % wrong matches (cheirality); Huber holds 1 cm at 10 % (§16) | ✅ `5d03362` |

## 8. From synthetic scenes to the real frontend

| # | Lesson | What gets written | Key result / test | Status |
|---|---|---|---|---|
| 8.1 | LandmarkManager | `rayAngle`, `triangulateTrack` (parallax ≥ 1.5°, depth > 0, reprojection ≤ 2.45 px) | rotation gives no parallax; bad/lost tracks dropped (§17) | ✅ `7b20cb8` |
| 8.2 | New landmarks mid-flight | `addLandmarks()`: only views still in the window, ≥ 2 views, timestamp, one update | long traverse: with creation it flies through (60 kf, 0.5 % drift) — found that GTSAM 4.2.0's IncrementalFixedLagSmoother corrupts its state when landmarks are marginalized (concepts §18) → upgraded to GTSAM 4.3 | 🔄 |
| 8.3a | `VioCore` | one class owning smoother + LandmarkManager; `addKeyframe()` = split → `addPose` → `updateTracks(pose(k))` → `addLandmarks`; a refused keyframe changes nothing | the 60-kf traverse through `VioCore` alone (< 1 cm exact, < 1 % drift with 0.5 px noise) | ✅ |
| 8.3b | Outlier removal | gate the NEWEST keyframe: `removeOutliersOf(k)` right after `addPose(k)` removes its factors > 10 px (slot indices as `factorsToRemove`); re-judging the whole window at 2.45 px crashes (concepts §20) | 20-30 % wrong matches at ~1 cm, 0 crashes, where Huber alone crashes or drifts | ✅ |
| 8.4 | Python ↔ C++ | pybind11 module `gtsam_vio_py` (`bindings.cpp`: ns→s, world→camera ↔ camera→world via `pose_conversions`, NumPy ids/pixels → `Observation`s); `backend.py` wrapper: bootstrap pair → `initialize`, frame index → backend k, `reset()` per segment | 7 Python tests drive the C++ backend on a synthetic flight (poses < 1 cm, conventions round-trip) | ✅ |
| 8.5a | Open loop on EuRoC | `examples/backend_euroc.py`: frontend as in lesson 5, every keyframe also to `Backend`; 4 trajectories + per-keyframe log `keyframes.csv` | MH_01: backend 0.128 m smoothed / 0.134 m online vs frontend 0.222 m at keyframes (0.235 m all frames), 0 refused keyframes, with the pose guess = backend's previous pose × frontend's short motion (frontend's absolute pose as guess broke down: 0.316 m). Outlier spike left at 84-118 s of segment 2 | ✅ |
| 8.5b | Closing the loop | `MonocularVO.apply_correction`: after every accepted keyframe the frontend slides rigidly onto the backend's pose (pose only: copying backend landmarks hurt and broke the bootstrap); `toGtsamPose` snaps R to an exact rotation (round-off doubled per keyframe in the closed loop); `backend_euroc.py --closed-loop` | MH_01 (scored like the open loop, split at frame 1135): frontend 0.235 -> 0.127 m, backend smoothed 0.128 -> 0.103 m, 0 refused, tracking never lost (one alignment over the whole flight: 0.29 m, ~6 % scale drift between halves, for the IMU to fix) | ✅ |

## 9. IMU preintegration

| # | Lesson | Content | Status |
|---|---|---|---|
| 9.1 | IMU data and noise | EuRoC IMU reader (int64 ns), `T_BS` camera↔IMU extrinsics, noise densities and random walks from the dataset YAML | ✅ |
| 9.2 | Preintegration | `PreintegratedImuMeasurements` / `PreintegratedCombinedMeasurements` between keyframes (thesis `fusion_core` pattern), states X/V/B | ✅ |
| 9.3 | Visual-inertial graph | `ImuFactor` + bias `BetweenFactor` + projection factors in the same fixed-lag smoother; body vs camera frame (projection factor with `body_P_sensor`) | ⬜ |
| 9.4 | What the IMU buys | gauge drops from 7 to 4 DOF (gravity fixes roll/pitch, accelerometer fixes scale); metric scale on EuRoC | ⬜ |

SOTA references: Forster et al. on-manifold preintegration (GTSAM), VINS-Mono, OKVIS, Kimera-VIO.

Decisions (2026-12-23): `X(k)` stays the camera pose, the IMU enters through `PreintegrationParams::body_P_sensor` (= inverse of cam0's `T_BS`); until lesson 10, gravity, scale and initial velocity/bias come from ground truth ("oracle init", labelled as such).

## 10. Visual-inertial initialization

| # | Lesson | Content | Status |
|---|---|---|---|
| 10.1 | Gyroscope bias | from rotations of the visual-only window vs integrated gyro | ⬜ |
| 10.2 | Gravity, velocity, scale | linear alignment of up-to-scale visual motion with preintegrated IMU (VINS-Mono style); gravity refinement on the sphere | ⬜ |
| 10.3 | Handover | rescale the map, rotate the world so z is up, seed V/B priors, start the VIO smoother; failure detection and retry | ⬜ |

SOTA references: VINS-Mono `visualInitialAlign`, ORB-SLAM3 inertial-only MAP initialization, Kimera's online initialization.

## 11. Real-time VIO on EuRoC (the fixed-lag smoother itself moved to 7.4)

| # | Lesson | Content | Status |
|---|---|---|---|
| 11.1 | Window and rate tuning | lag length, keyframe rate, extra ISAM2 updates (`kExtraIsamUpdates`) vs accuracy and latency; timing per keyframe | ⬜ |
| 11.2 | Explicit landmarks vs smart factors | `SmartProjectionPoseFactor` (Kimera) vs our `L(j)` variables: accuracy, speed, marginalization fill-in | ⬜ |
| 11.3 | Robustness | tracking loss and recovery with the IMU bridging gaps; re-initialization; all EuRoC sequences, comparison with published numbers | ⬜ |

## 12. Loop closure (from VIO to SLAM)

| # | Lesson | Content | Status |
|---|---|---|---|
| 12.1 | Keyframe database | keyframes leaving the window go to a full-history pose graph (separate ISAM2), with descriptors | ⬜ |
| 12.2 | Place recognition | bag of words (DBoW2-style, ORB) vs a learned global descriptor (NetVLAD-style); candidate retrieval | ⬜ |
| 12.3 | Geometric verification | 2D-3D matching + PnP RANSAC, relative pose with scale (Sim(3) for mono, SE(3) with IMU) | ⬜ |
| 12.4 | Pose-graph optimization | loop `BetweenFactor`s, robust verification with GNC (`GncOptimizer`), correcting the map and feeding the result back to the VIO window | ⬜ |

SOTA references: ORB-SLAM2/3 (BoW + Sim(3) + essential graph), VINS-Fusion loop module, Kimera-PGMO, DROID-SLAM global BA.

## After 12: integration

- ROS 2 node (`gtsam_vio` component): image + IMU in, odometry out, thesis-style parameters.
- Bringup launch and config, joining the PX4 autonomy Docker compose (`px4-ros2-autonomy`, same `osrf/ros:jazzy-desktop` base).
- Visual odometry into PX4 EKF2 (`VehicleOdometry`), latency and frame conventions (FRD/NED vs camera).
