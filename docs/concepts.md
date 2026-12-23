# Concept notes

Explanations of points that came up while building this project and are easy
to forget or get wrong. Each section is self-contained. New sections are added
as the lessons progress.

---

## 1. Frame notation: what `p_WB`, `R_WB`, `T_BS` mean

Two letters after a symbol name a pair of coordinate frames:

- `p_WB`: position of **B** (body/IMU) expressed in **W** (world).
- `R_WB`: rotation that rewrites a body-frame vector in world axes:
  `v_W = R_WB · v_B`.
- `T_BS`: rigid transform (4×4) of the camera (S = sensor) in the body frame.
  Its right column is the camera position on the body, `p_BC`.

Letters chain like dominoes. The inner letters must match and cancel:

```
R_WB · R_BC = R_WC          p_WB + R_WB · p_BC = p_WC
```

If the letters don't chain, frames have been mixed up. Vectors can only be
added when they're expressed in the same frame (the same first letter).

Frames used so far:

| Letter | Frame |
|---|---|
| W | world (EuRoC: motion-capture frame; VO: the first bootstrap camera) |
| B | body = IMU |
| C / S | camera (EuRoC calls it "sensor") |

---

## 2. The same point, described from different viewpoints (`X_w`, `X_kf`, `X_cur`)

`X_w`, `X_kf` and `X_cur` are **one physical point**. The suffix says
**who describes it**:

- `X_w`: in world coordinates.
- `X_kf`: in the keyframe camera's coordinates (x right, y down, z forward).
- `X_cur`: in the current camera's coordinates.

Example: keyframe camera at world (2, 0, 0) heading 10°, current camera at
the same spot heading 13°:

```
X_w   = ( 3.00, 0.50, 5.00)
X_kf  = ( 0.12, 0.50, 5.10)    almost straight ahead of the keyframe camera
X_cur = (−0.15, 0.50, 5.10)    after 3° more turn, slightly to the left
```

The point never moves. Only the describers differ (like "3 blocks east of the
town square" versus "1 block to my right").

---

## 3. Pose conventions: world→camera vs camera→world

### What `Pose` in `vo.py` stores (world → camera, the OpenCV convention)

```
X_cam = R · X_world + t
```

**`t` is not the camera position.** With camera position `C`:

```
X_cam = R · (X_world − C)        (subtract position, then rotate into camera axes)
      = R · X_world − R·C   →   t = −R·C
C = −Rᵀ · t                      (this is Pose.center)
```

Example: camera at C = (2, 0, 0) with a 10° heading has `t = (−1.97, 0, −0.35)`.
Trajectories and evaluation always use `pose.center`, never `pose.t`.

OpenCV (`solvePnP`, `recoverPose`, `projectPoints`) uses this convention.

### The other convention (camera → world)

```
X_world = R' · X_cam + t'        R' = Rᵀ,   t' = C (the camera position)
```

Here `t'` **is** the camera position. **GTSAM `Pose3`**, ROS `tf` and most
robotics code use this. In frame notation: VO `Pose` = `(R_CW, t_CW)`, GTSAM
wants `(R_WC, p_WC)`. **Poses passed from the VO to GTSAM must be inverted.**
Mixing the two conventions is one of the most common SLAM bugs: the code runs
and the trajectory is nonsense.

---

## 4. `Pose.relative_to`: from the keyframe camera to the current camera

```python
def relative_to(self, reference):
    rotation = self.R @ reference.R.T
    return Pose(rotation, self.t - rotation @ reference.t)
```

`current.relative_to(keyframe)` maps keyframe-camera coordinates to
current-camera coordinates by going through the world:

```
hop 1 (undo keyframe pose):   X_w   = R_kfᵀ · (X_kf − t_kf)
hop 2 (apply current pose):   X_cur = R_cur · X_w + t_cur
combined:                     X_cur = (R_cur R_kfᵀ) · X_kf + (t_cur − R_cur R_kfᵀ t_kf)
```

The rotation `R_cur · R_kfᵀ` is the turn **between** the two cameras. The
world headings cancel. In the example from section 2, headings of 10° and 13°
give `rel.R` = a 3° turn, and `rel.t = 0` because the camera didn't move.

---

## 5. Quaternions

- `q = (w, x, y, z) = (cos θ/2, sin θ/2 · axis)`: a turn by θ about a unit axis.
- **`q` and `−q` are the same rotation** (half-angle). This matters when
  comparing or averaging quaternions.
- Matrix form (Hamilton):
  `R = (w² − |v|²) I + 2 v vᵀ + 2w [v]×`, with `v = (x, y, z)`.
- Two traps:
  1. **Element order:** EuRoC, GTSAM and Eigen print `(w, x, y, z)`; ROS
     messages and SciPy use `(x, y, z, w)`.
  2. **Hamilton vs JPL:** JPL gives the inverse rotation for the same four
     numbers. EuRoC, ROS, GTSAM and Eigen use Hamilton.
- EuRoC ground truth stores quaternions with 6 decimals, so their norms are
  off by up to 7e-5. The reader renormalizes errors below 1e-3 and rejects
  anything larger.

---

## 6. Timestamps

- EuRoC timestamps are nanoseconds since 1970 (~1.4 × 10¹⁸). **float64 can
  only represent every 256th nanosecond** at that size, so they are read and
  kept as int64.
- When interpolating, subtract in int64 first and convert to float after:
  `(q − t0).astype(float) / (t1 − t0).astype(float)`.
- MH_01 has 2,910 camera timestamps that exactly match a ground-truth sample.
  The other 728 are **exactly 256 ns off**: the dataset's own pipeline
  float-rounded the ground-truth timestamps. Exact-match lookups would silently
  drop 20% of the frames, so interpolation is used.
- Interpolation never extrapolates (22 camera frames at each end of MH_01 have
  no ground truth) and never bridges ground-truth gaps over 20 ms.

---

## 7. Ground truth tracks the body, not the camera

EuRoC ground truth is the IMU pose (`p_WB`, `q_WB`). The camera is mounted
6.89 cm away (`T_BS`). The offset rotates with the drone:

```
p_WC = p_WB + R_WB · p_BC
```

Sanity checks on MH_01: the camera-to-body distance stays at 0.068903 m in
every sample, and the camera's optical axis points about 19° below horizontal.

---

## 8. Monocular scale, alignment and ATE

- A single camera can't measure absolute size. The VO's world is the first
  bootstrap camera (origin and axes), and **the first baseline = 1 unit**.
- To compare with ground truth, the trajectory is **slid, turned and resized**
  onto the truth with the closed-form Umeyama alignment (SVD of the
  cross-covariance; flip the last axis if it would give a reflection; the scale
  is the ratio of spreads). The error that remains is the **ATE**.
- **Each segment is aligned separately**, because each restart has its own
  origin and scale.
- Collinear trajectories can't be aligned (the rotation about the line is
  undetermined). Planar ones are fine.
- Baseline on MH_01 (lesson 5): ATE 0.235 m. The main error is **scale
  drift**: the local scale varies between 0.69 and 0.88 m per unit within one
  segment. Cause: each new landmark is triangulated from current pose
  estimates, and earlier estimates are never corrected.

---

## 9. Initialization (bootstrap) and segments

- Initialization happens at the start and **after every loss**. A loss clears
  the map, anchors and keyframes, and increments `segment` (at the moment of
  loss). The lost frame becomes the new reference.
- **Every initialization is a new world: new origin, new scale, with no link to
  the previous segment.**
- The bootstrap pair is the **reference frame** (an earlier frame held while
  waiting) plus the **current frame** where initialization succeeds:
  - fewer than 25 shared tracks: replace the reference with the current frame;
  - median shift under 10 px, or the geometry fails: keep waiting;
  - success: both frames become keyframes. The reference has the identity pose
    (the world origin) and the current frame has `(R, t)` with `|t| = 1` (the
    unit of length).
- **Essential matrix: only during bootstrap.** Every attempt runs
  E (RANSAC) → recoverPose → triangulation + quality checks, using only the
  two frames.
- **Triangulation: all the time.** During tracking, poses come from PnP, and
  new points are triangulated between anchor frames and the current frame with
  those known poses. New points therefore inherit the bootstrap scale and its
  errors.
- SOTA alternatives to restarting: ORB-SLAM relocalization (bag-of-words +
  PnP into the old map); the ORB-SLAM3 Atlas (new map, merged later); VIO
  keeps going through visual failures thanks to the IMU.

---

## 10. Keyframes

### There's one stream, and keyframes are a saved subset

Every frame (20 Hz on EuRoC) goes through `vo.update()`. A keyframe is a frame
we decided to keep. `self.keyframes` holds them in order, each with its own
`index`, `timestamp_ns`, `pose` and `observations`.

### `latest` is always a previous frame

`_maybe_add_keyframe()` does this, in order:

1. `latest = self.keyframes[-1]`: read the last saved keyframe (from the past).
2. Compare the current frame with it.
3. Only then, possibly append the current frame.

So `latest` is never the current frame. Real MH_01 timeline:

```
1161 bootstrap → [ref, 1161]
1162 vs 1161: 1 frame apart, too soon
1163…1174 vs 1161: shift growing, < 15 px
1175 vs 1161: ≥ 15 px → saved → [ref, 1161, 1175]
1176…1189 vs 1175
1190 vs 1175: ≥ 15 px → saved
```

Each frame is compared with the same fixed `latest` until a new keyframe is
saved, so the shift builds up over several frames.

### The rules

- At least 2 frames since the last keyframe.
- **overlap:** fewer than 50% of the keyframe's features are still tracked.
  Checked first, because it's the urgent case.
- **parallax:** the median **rotation-compensated** shift of the shared
  features is at least 15 px. 15 px ≈ focal length (458) × 2°, which matches
  the triangulation rule `min_parallax_deg = 2`. The median ignores a
  minority of bad tracks.
- Keyframes store **all** tracked features (future landmarks need this view
  too), except observations rejected by PnP in that frame.

### Rotation compensation

Turning shifts pixels but gives no depth. For each shared feature:

```
ray       = K⁻¹ · [u, v, 1]          pixel → direction (keyframe camera)
rotated   = R_rel · ray              R_rel = current.relative_to(keyframe).R
predicted = K · rotated, ÷ z         where pure rotation would put it
parallax  = |actual − predicted|     what's left is due to translation
```

No depth is needed: pure rotation moves every point as if it were infinitely
far away. Example (same point as section 2):

| Case | Plain shift | Predicted (rotation only) | Compensated shift |
|---|---|---|---|
| A: turn 3° only | 24.0 px | equals the actual pixel | 0.0 px: no keyframe |
| B: turn 3° + 20 cm sideways | 41.8 px | (362.5, 284.9) | 17.8 px: keyframe |

On MH_01, rotation causes more image motion than translation (median 3.2 px
versus 2.5 px per frame). Without compensation: keyframes every 2 frames, 7 cm
apart. With it: every 6 frames, 18 cm apart, half as many keyframes.

SOTA: VINS-Mono gets `R_rel` from the gyroscope; DSO from its pose estimate
(as we do); ORB-SLAM doesn't compensate and culls redundant keyframes instead.

---

## 11. Workflow: run once, analyze many times

```bash
# Slow (minutes): run the VO, record one CSV row per frame
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python examples/live_vo.py \
    --sequence /mnt/ubuntu-data/datasets/euroc/MH_01_easy --headless --trajectory ~/run.csv

# Fast (seconds): analyze the recording against ground truth
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python examples/evaluate_trajectory.py \
    /mnt/ubuntu-data/datasets/euroc/MH_01_easy ~/run.csv        # ATE (x, y, z columns)
env -u PYTHONPATH -u PYTHONHOME .venv/bin/python examples/keyframe_stats.py \
    /mnt/ubuntu-data/datasets/euroc/MH_01_easy ~/run.csv        # keyframes (keyframe column)
```

`env -u PYTHONPATH -u PYTHONHOME` keeps a sourced ROS environment out of the
venv's Python.

---

## 12. Docker and GTSAM

- GTSAM (4.2.0 until lesson 8.2, now 4.3.0, see §18) is built from source in `docker/Dockerfile` (stage `gtsam`) into
  `/usr/local`, as in the thesis workspace. Options: `GTSAM_BUILD_UNSTABLE=ON`
  (for `IncrementalFixedLagSmoother`), `GTSAM_USE_SYSTEM_EIGEN=ON`,
  `GTSAM_WITH_TBB=ON`, `GTSAM_BUILD_WITH_MARCH_NATIVE=OFF`.
- **Why system Eigen and no `-march=native`:** GTSAM objects contain Eigen
  types with alignment requirements. If GTSAM and our code are compiled with
  different Eigen copies or CPU instruction sets, they can disagree about
  memory layout and crash at runtime, often far from the real cause.
- **Version string:** the 4.2.0 release reports `GTSAM_VERSION_STRING "4.2a9"`
  in `config.h`, but the libraries are `libgtsam.so.4.2.0`, the same as the
  thesis build. Compare library names, not that string.
- **The thesis binary can't be reused:** it links Boost 1.74 (Ubuntu 22.04),
  while this machine and the image use Boost 1.83 (Ubuntu 24.04).
- **pytest plugins:** the venv uses `--system-site-packages` to see ROS Python
  packages. ROS's `launch_testing` pytest plugin breaks on pytest 9, so the
  image sets `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
- **NumPy:** the venv has NumPy 2.5 (locked); ROS's system SciPy and
  `cv_bridge` expect NumPy 1.x. That's harmless until a ROS node imports them,
  and has to be resolved when the VIO becomes a ROS 2 node.
- **One iSAM2 `update()` = one linearization step**, not a full solve. In the
  build smoke test, a landmark guessed at (1.2, 0.4, 4.0) with truth (1, 0.5, 5)
  came out at (1.04, 0.48, 4.8) after a single update: closer, not converged.
  More updates (or `relinearizeSkip`/extra `update()` calls) continue the
  convergence. Batch Levenberg–Marquardt iterates until converged.

## 13. Batch bundle adjustment vs ISAM2: same graph, different feeding

**The graph is identical.** Projection factors, priors, keys `X(k)`/`L(j)`
and noise models are the same whether you solve with Levenberg-Marquardt or
ISAM2. What differs is how the graph reaches the solver:

| | Batch (Levenberg-Marquardt) | ISAM2 |
|---|---|---|
| Input | the whole graph + all initial values, once | only the *new* factors + *new* variables, per keyframe |
| Work per call | re-solves everything, iterates to convergence | updates the existing solution; only the part of the Bayes tree the new factors touch is recomputed |
| One call is | a full solve (many iterations) | **one** Gauss-Newton step (see §12) |
| Final accuracy | to machine precision | to the relinearization threshold |

**Rule for `isam.update(new_factors, new_values)`:** every variable is
inserted in `new_values` exactly once — in the same update as, or before,
the first factor that uses it. Inserting a key twice throws; a factor on a
key ISAM2 has never seen throws.

**Why ISAM2 stops short of the exact answer.** ISAM2 keeps each variable's
linearization point fixed until its accumulated correction exceeds
`relinearizeThreshold` (we use 0.01). Below that, it keeps solving the
*linear* approximation and never re-linearizes. Measured on the 6-keyframe
synthetic scene with exact pixels (lesson 7.2):

```
after the last keyframe   error 5.89
1 extra update            error 6.4e-5   max pose error 0.03 mm
2+ extra updates          error 3.7e-5   max pose error 0.02 mm   ← stays here
batch LM, same problem    error 4e-25
```

0.02 mm is irrelevant next to real pixel noise (0.5 px of noise gives ~1-2 cm
here), so the threshold is a good trade: much less relinearization work per
keyframe. Lower it only if a test or an application needs the last decimals.

**A new pose needs enough factors.** A Pose3 has 6 unknowns; each pixel gives
2 equations, so a keyframe with fewer than 3 observations of known landmarks
is undetermined and ISAM2 throws `IndeterminantLinearSystemException`. That's
why `addPose()` refuses keyframes with too few usable observations
(`kMinKeyframeObservations = 6`, a margin over the minimum of 3).

## 14. Gauge freedom: fix exactly 7 degrees of freedom, no more

Pixels only tell you how things look *relative to each other*. Move the whole
scene (3 DOF), rotate it (3 DOF) or scale it (1 DOF) — every projection is
unchanged. Monocular bundle adjustment therefore has **7 gauge degrees of
freedom** that the data cannot decide; something else must.

| Anchoring | DOF fixed | Result (6-keyframe synthetic scene) |
|---|---|---|
| none | 0 | ISAM2 throws `IndeterminantLinearSystemException` |
| prior on X(0) | 6 | still throws: scale is free |
| priors on X(0) **and** X(1) | 12 | solves, but X(1) is **frozen**: if the bootstrap pose is 5.6 mm off, errors grow to 19 cm by keyframe 5 |
| prior on X(0) + range(X(0), X(1)) | 7 | X(1) corrected to 0.1 mm; errors 1.6 cm (same as a perfect bootstrap) |

**Over-anchoring is the subtle trap.** Fixing too *few* DOF fails loudly
(exception). Fixing too *many* fails silently: the solver obeys the extra
constraint, so a wrong bootstrap pose is baked into the map forever. In real
VO the bootstrap comes from the essential matrix and is never exact — so hold
only what *defines* the frame: X(0) (origin and axes) and the baseline length
(the unit of length). The baseline *direction* and X(1)'s orientation are
measurements like any other and must stay free.

**A stiff anchor can inflate the reported error.** ISAM2 does not apply
corrections below `relinearizeThreshold`, so a stiff factor can be left
unsatisfied by a tiny amount. With σ = 1e-6, a 0.2 mm leftover in the
baseline counts (2e-4 / 1e-6)² / 2 ≈ 2·10⁴ — the graph error looked broken
while every pose was right. σ = 1e-3 (0.1 % of a unit baseline) gives the
same poses and an error at the true noise floor. Lesson: when the error looks
wrong, check the *estimates* before trusting the *number*, and check which
factor contributes it.

With an IMU (lesson 9+) gravity makes roll and pitch observable and the
accelerometer makes scale observable: VIO has only **4** gauge DOF
(position + yaw), which is why VINS-Mono fixes only those.

## 15. Fixed-lag smoothing with landmarks: timestamps mean "last touched"

`gtsam::IncrementalFixedLagSmoother(lag, isam2_params)` is ISAM2 plus a rule:
after each `update(factors, values, timestamps)`, every variable whose
timestamp is older than `newest_timestamp − lag` is **marginalized** — removed,
with its information kept as a prior (a `LinearContainerFactor`) on its
neighbours. The graph stays bounded; the cost per keyframe stays flat.

The timestamp is the smoother's only notion of "still needed", so set it to
**when the variable was last involved**, not when it was created:

| Variable | Timestamp | Why |
|---|---|---|
| pose X(k) | keyframe time | involved only in its own keyframe's factors |
| landmark L(j) | time of its **latest observation**, refreshed every time | a point the camera still sees is still needed |

Putting a key that already exists into `new_timestamps` just moves its
timestamp forward; the variable is not re-inserted (that would need
`new_values`, and would throw).

In the thesis (GNSS/IMU), every variable belonged to one instant, so "creation
time" and "last touched" were the same. Landmarks are the first variables that
live across many keyframes. Measured (lesson 7.4, 30 keyframes at 5 Hz, 2 s
window):

```
timestamps never set     nothing marginalized: the graph keeps growing (window test fails)
landmarks at creation    all landmarks marginalized at t = 2.2 s → keyframe 12 has 0 usable observations
landmarks refreshed      10-11 poses in the window, ~1200-1330 factors, poses within ~1.3 cm
```

**Gauge after marginalization.** Keyframes 0 and 1 carry the prior and the
range factor. When they leave the window those factors are folded into the
marginal prior on the remaining variables, so the 7 gauge DOF stay fixed —
verified by `FixedLag.AccuracyHoldsAfterTheAnchorsAreMarginalized`.

**Eigen gotcha with Values.** `values.insert(key, a + b)` with Eigen vectors
does not compile (a wall of `GenericValue` / `CwiseBinaryOp` errors): `a + b`
is an unevaluated *expression*, not a `Point3`. Wrap it:
`values.insert(key, gtsam::Point3(a + b))`.

## 16. Outliers and robust losses: bounding how hard one factor can pull

A Gaussian noise model costs ½(r/σ)². Its **pull** on the solution (the
gradient) grows linearly with the residual: a 50 px wrong match pulls 50× as
hard as a 1 px inlier, and contributes 2500× the cost. One bad match can
dominate hundreds of good ones.

A robust M-estimator changes the cost beyond a threshold k (in sigmas). It is
easiest to read as a **weight** on each factor, recomputed at every iteration:

| Loss | Cost for large r | Weight w(r) | Pull of a 50 px outlier (k = 1.345) |
|---|---|---|---|
| Gaussian | r²/2 | 1 | 50 |
| Huber | k·\|r\| − k²/2 | 1 if \|r\| ≤ k, else k/\|r\| | **1.345** (capped) |
| Cauchy | (k²/2)·log(1 + (r/k)²) | 1 / (1 + (r/k)²) | ~0.07 (fades away) |

In GTSAM: `noiseModel::Robust::Create(mEstimator::Huber::Create(k), gaussian)`.
The factor's `unwhitenedError()` is still the raw pixel error; only the cost
and the weight change.

**Measured** (30-keyframe flight, 0.5 px noise, wrong matches moved 20-80 px,
worst pose error in the window after the flight):

```
                 0 %      1 %      5 %      10 %     20 %
Gaussian        0.8 cm   THROWS   THROWS   THROWS   THROWS
Huber 1.345     0.8 cm   0.8 cm   1.1 cm   1.0 cm   THROWS
Cauchy 2.45     0.8 cm   0.8 cm   0.8 cm   0.8 cm   1.0 cm
```

**Why Gaussian throws instead of just being inaccurate.** iSAM2 takes
undamped Gauss-Newton steps. One 50 px residual produced a step that pushed a
landmark *behind* all the cameras that see it (GTSAM: `CheiralityException:
Landmark l53 moved behind camera x0..x4`). Behind the camera a projection is
undefined, so the factor returns zero Jacobians; the landmark is then
unconstrained and the linear system is singular → `IndeterminantLinearSystemException`.

**Huber vs Cauchy.** Cauchy survives more outliers because a wrong match's
weight goes to ~0, but the same property lets it ignore *good* measurements
when the estimate is far off (bad initial guess), and its cost is not convex.
Huber is convex and safe, but every outlier keeps a small, constant pull —
enough to break at ~20 %. The standard recipe (ORB-SLAM, Kimera): **robust
loss to survive, then detect and remove** factors whose error exceeds a
chi-square bound (2 DOF, 95 %: 5.991 → √5.991·σ = 2.45 px), then optimize
again without them.

## 17. When a track becomes a landmark: parallax angle, not pixel motion

A new KLT track can only become a landmark once its depth is known, and depth
comes from **seeing the point from two different places**. The measure is the
**angle between the two viewing rays** (in the world frame):

```
ray direction (world) = R_wc · K⁻¹ · (u, v, 1)
parallax              = angle between the two directions
```

- **Rotation does not count.** Turning the camera by 10° moves a pixel ~80 px,
  but the ray in the world is the same line: parallax 0. (Same reason as the
  rotation-compensated keyframe rule, §10.)
- **Depth accuracy ∝ angle.** Depth error ≈ depth × (pixel noise / f) / angle.
  At 1.5° (0.026 rad), 1 px noise and f = 458: ≈ 0.0022 / 0.026 ≈ 8 % of the depth.
  Wait for a larger angle → better depth but later landmarks.
- Our rule (`kMinTriangulationAngleDeg = 1.5`): triangulate as soon as the newest
  ray makes ≥ 1.5° with any earlier ray of the track, then check the point is in
  front of every camera and every observation reprojects within 2.45 px; else
  drop the track.
- **Lost tracks never come back.** KLT gives a re-detected corner a new id, so a
  pending track missing from a keyframe is deleted.

**Backend triangulates, not the frontend.** The frontend's poses come from PnP
against a map that drifts; the backend's keyframe poses are optimized. New
landmarks are therefore born in the backend (ORB-SLAM's LocalMapping and
Kimera's smart factors do the same).

**GTSAM gotcha: three exception types.** `triangulatePoint3(..., optimize=true)`
can throw `TriangulationUnderconstrainedException` and
`TriangulationCheiralityException` (both `std::runtime_error`), and — from the
nonlinear refinement when the DLT point is behind a camera —
`gtsam::CheiralityException`, which derives only from `std::exception`.
Catching `std::runtime_error` lets the third one escape; catch `std::exception`.

## 18. GTSAM 4.2.0: IncrementalFixedLagSmoother breaks when landmarks leave the window (→ upgraded to 4.3)

**Symptom.** On a long flight where points leave the view, a few keyframes
after a batch of landmarks is marginalized, the smoother throws
`Requested variable 'l212' is not in this VectorValues` — from
`calculateEstimate()`, and if that is not called, from the next `update()`.
The smoother's internal state is corrupted; nothing recovers it.

**Where.** `ISAM2::calculateEstimate → updateDelta → optimizeWildfireNode`:
the Bayes tree still references a landmark that `marginalizeLeaves` removed.
A full solve (`calculateBestEstimate`) fails too. Not influenced by
relinearization settings, factor caching, QR vs Cholesky, Dogleg, factor-slot
reuse or the anchor sigma (all tested). Reported on the GTSAM users list since
2019 (as recent as 2024), no upstream fix.

**Why the thesis never hit it.** Every thesis variable (X, V, B) belonged to one
keyframe and left the window together with it. Landmarks live across many
keyframes and leave the window on their own — the pattern that triggers it.

**Measured** (synthetic sideways flight, 0.5 px noise, 2 s window):

```
                                    iSAM2 (IFLS)        BatchFixedLagSmoother
bootstrap landmarks only            crash at kf 21      no crash (runs out of landmarks)
with landmark creation, 120 kf      crash at kf 84      —
clean 30-kf flight, last pose       0.56 cm             2.31 cm
1 % wrong matches, worst pose       0.83 cm             3.03 cm
10 % wrong matches                  1.01 cm             IndeterminantLinearSystem
5 fixed-lag tests, total time       0.65 s              2.5 s
```

The batch smoother avoids the crash but is ~4× less accurate and ~4× slower on
this problem, so it is not a drop-in fix.

**Fixed in GTSAM 4.3.2** (develop `1d4f164`, tested with a standalone repro
using only the smoother, identical code for both versions):

```
                                    GTSAM 4.2.0               GTSAM 4.3.2
bootstrap landmarks only (5 seeds)  crash at kf 16-31         runs until landmarks really run out (kf 42-45)
with creation, 150 kf (5 seeds)     final err .162 .160 .485 .586 .424   identical
```

On 4.2.0 the crash needs landmarks to drain without replacement — on a drone
that is a blank wall, motion blur, a fast turn or tracking loss, and the
backend would not recover. The other way around it on 4.2.0 is smart factors
(landmarks are never variables, so never marginalized; Kimera-VIO's route).

**Debugging lesson.** When a library throws from deep inside, reproduce it
with the smallest raw use of the library (here: the smoother without our
class), backtrace with `gdb -ex "catch throw"`, and vary one setting at a time
before blaming or patching your own code.

**Decision (lesson 8.2): the backend moved to GTSAM 4.3.** The thesis stays on
4.2.0 (its graph never triggers the bug). Code impact: GTSAM 4.3 uses
`std::shared_ptr`, so `boost::make_shared` → `std::make_shared` and
`boost::dynamic_pointer_cast` → `std::dynamic_pointer_cast`; the factor,
smoother and `Values` APIs we use are unchanged.

## 19. The per-keyframe pipeline: known landmarks first, new ones second

Every keyframe goes through the backend in this order (lesson 8.2; it becomes
`VioCore::addKeyframe` in 8.3):

```
observations of keyframe k
   ├── tracks that ARE landmarks ──► addPose(k, t, pose_guess, known)   → X(k) optimized
   └── tracks that are NOT ────────► LandmarkManager::updateTracks(k, pose(k), tracks)
                                         └── tracks with ≥ 1.5° parallax, triangulated ──► addLandmarks(t, new)
```

- **Known first:** the new pose is fixed by points the graph already trusts;
  only then is it good enough to triangulate new points from.
- **Triangulate with `pose(k)`**, the optimized pose, not the PnP guess.
- **Only views still in the window** become factors: a factor on a marginalized
  pose would reference a key the smoother no longer has. Fewer than 2 such views
  → the point is undetermined (3 unknowns, 2 equations) → skip it.
- Measured on the 60-keyframe traverse (every bootstrap landmark leaves the
  view): bootstrap landmarks only → `addPose` runs out of known points around
  keyframe 45; with creation → all 60 keyframes, ~190 landmarks in the window,
  ~240 created, drift 7.7 cm over 15 units (0.5 %) with 0.5 px noise.

## 20. Removing outliers from iSAM2: gate the newest keyframe, don't re-judge the window

Lesson 8.3b. `findOutliers()` only lists bad factors; removing them means
passing their **slot indices** (positions in `smoother_.getFactors()`) as
`factorsToRemove` in a smoother update. *When* and *which* factors to remove
matters far more than expected. Measured on GTSAM 4.3, 30-keyframe flight,
0.5 px noise, wrong matches 20-80 px, 5 outlier patterns each, worst pose
error in the window (Gauss-Newton iSAM2):

```
                                     10 %            20 %            30 %
Huber only (rough guesses)           1.04 cm         1/5 throw       1/5 throw, 2.7 cm
remove ALL factors > 2.45 px         0.84 cm         3/5 throw       5/5 throw
  (after 2 extra steps)
gate NEWEST keyframe > 10 px         0.85 cm         0.90 cm         1.07 cm   (0 throws in 30 runs)
  (right after addPose)
```

Why "remove everything that looks bad" fails:
- **Right after `addPose()` only one solver step has run**: the estimate has not
  settled, so *good* factors exceed 2.45 px (on clean data it removed 15 good ones).
- **Removing factors deep in the window** changes old, well-settled structure;
  landmarks lose constraints and iSAM2 hits indeterminant systems.

Why gating the newest keyframe works:
- Wrong matches only ever **enter** through the newest keyframe; older factors
  were already judged when they arrived.
- At that moment the rest of the window is converged, so the new pose is pinned
  by the majority of its observations (Huber keeps the wrong ones from pulling hard).
- 10 px sits far above the noise (0.5-1 px) and far below a typical wrong match
  (tens of px). On clean data it removes nothing. With 20 % wrong matches and
  rough pose guesses (~23 px), ~9 % of removals are good measurements (one step
  has not fully settled the new pose); that costs no accuracy. Errors between
  2.45 and 10 px stay in the graph, softened by Huber.
- Removing one of the newest factors never leaves a landmark with < 2 factors:
  `addPose()` only uses landmarks that already have their own views.

iSAM2's damped Dogleg steps instead of Gauss-Newton changed little. The real
frontend's PnP RANSAC already drops most wrong matches before a keyframe is
made; the backend gate is the second line of defence.

## 21. Python ↔ C++ with pybind11: two layers, and the NumPy 2 trap

Lesson 8.4. The frontend (Python) calls the backend (C++) through a compiled
module, `gtsam_vio_py` — a `.so` that `import` loads like `cv2` or `numpy`.

```
frontend   backend.add(keyframe)                     Keyframe objects, frame indices
backend.py  core.add_keyframe(k, ns, R, t, ids, px)  bookkeeping: bootstrap pair, numbering, segments
bindings.cpp  ns -> s, (R,t) -> Pose3, arrays -> Observations     the ONLY place conventions meet
VioCore     addKeyframe(k, t, Pose3, observations)
```

- **Conventions live in C++** (`pose_conversions`): the C++ ROS node will need them
  anyway, `toGtsamPose` validates the pose, and two copies of a formula drift apart.
- **Frame index -> backend k:** `initialize` creates X(0), X(1); the frontend's
  keyframes are frames 0, 7, 15, ... The wrapper maps them, and maps a keyframe only
  after `add_keyframe` succeeded, so a refused keyframe leaves no gap.
- **New segment -> new VioCore:** a new world frame and a new unit of length.
- **Exceptions cross over:** `std::invalid_argument` -> `ValueError`,
  `std::runtime_error` -> `RuntimeError`.

**The trap:** Ubuntu's apt pybind11 (2.11) predates NumPy 2. With the venv's
NumPy 2.x, its array conversion segfaults inside the first call that passes a
NumPy array — while every C++ test passes. Under a debugger started with the
system Python (NumPy 1.26) it "worked", which hid the cause. Fix: pybind11 3.1
from pip; `CMakeLists.txt` requires >= 2.12, so an old one fails at configure
time instead of crashing at run time.

## 22. Open loop on real data: the frontend's pose is a bad guess for the backend

Lesson 8.5a, EuRoC MH_01. The frontend and the backend each keep their own map,
and in an open loop nothing keeps them aligned: their scales drifted ~15 % apart.
Using the frontend's **absolute** PnP pose as the backend's starting guess worked
early in a segment and failed later:

```
                      segment 0   segment 1   MH_01 ATE   refused
frontend (lesson 5)    5.4 cm      28 cm      0.235 m       -
backend, frontend pose 1.4 cm      40 cm      0.316 m       1      as guess
backend, chained guess 1.0 cm      16 cm      0.128 m       0      (smoothed)
```

The failure chain (per-keyframe log, `keyframes.csv`): the guess sits tens of cm
off in the backend's frame -> after one solver step good measurements are still
> 10 px off -> the gate removes ~half of each keyframe's factors -> the pose stays
wrong -> new tracks fail triangulation (new landmarks ~50 -> ~6 per keyframe) ->
the window thins out -> the next guess is worse -> indeterminant system.

**Fix:** guess(k) = backend's optimized pose of the previous keyframe, moved by the
frontend's motion since then (`Pose.relative_to`). A short relative motion stays
accurate when the absolute pose has drifted. VINS-Mono and ORB-SLAM predict the
next pose the same way (last optimized state + short motion / motion model).
Test: `tests/test_backend.py::test_pose_guess_follows_the_backend_not_the_drifting_frontend`.


## 23. Pose3 is a transformation T; transformTo/From; retract and the exp map

**Pose3 = T.** A `Pose3` is the 4x4 rigid transformation `T = [R t; 0 1]`
(SE(3)), stored as `Rot3` + `Point3`; `pose.matrix()` gives the 4x4.

| matrix | Pose3 |
|---|---|
| `T·p` | `transformFrom(p)` = `R·p + t` |
| `T⁻¹·p` | `transformTo(p)` = `Rᵀ·(p − t)` |
| `T_a·T_b`, `T⁻¹`, `T_a⁻¹·T_b` | `a * b`, `inverse()`, `a.between(b)` |

A T always has a direction. `X(k)` is T_wc (camera -> world): `transformFrom`
takes a camera-frame point to the world, `transformTo` takes a world point into
the camera frame (`landmark_manager.cpp`: `transformTo(point).z() <= 0` = behind
the camera; `PinholeCamera::project` does the same before dividing by z). The
frontend's `Pose(R, t)` is T_cw, so its `R·x + t` is GTSAM's `transformTo(x)`.

**Why not add corrections to the matrix?** R + small numbers is no longer a
rotation (columns stop being unit length and perpendicular). A correction is
instead "turn this much about this axis": 3 numbers ω, direction = axis,
length = angle in rad. The **exp map** turns ω into a valid rotation matrix
(`exp((0, 0.1, 0))` = 5.7° about y); for a pose, 6 numbers ξ (3 turn, 3 move).

**Retract** applies a correction: `T_new = T · exp(ξ)` (`pose.retract(xi)`);
the moves are in the pose's own (camera) frame. Its inverse, `localCoordinates`
(log map), gives the ξ between two poses. Globe analogy: the solver does
arithmetic on a flat sheet touching the globe; retract walks the steps on the
globe, so the result always stays a valid pose.

In every `smoother_.update()` (one Gauss-Newton step): linearize, solve one small
vector per variable (6 per `X(k)`, 3 per `L(j)`), then `X(k).retract(ξ)` and
`L(j) + δ`. Hence a projection factor's Jacobians are 2x6 (pose) and 2x3 (landmark).

## 24. Which frames exist: no ENU (yet), and where axis conversions will come in

**Our VO world is not ENU.** It is the first bootstrap camera's frame
(`MonocularVO` docstring): origin at that camera, its axes (x right, y down,
z forward: RDF, OpenCV), arbitrary scale. Every camera is RDF too, so a pose's
`R, t` already says everything: there is no fixed axis swap between "world" and
"camera". If camera 0 was tilted 20° down, the world is tilted 20° too: a camera
alone cannot tell where up is.

Camera -> world is written inline wherever needed, `Xw = Rᵀ (Xc − t)`:
`Pose.center` (`−Rᵀt`, the camera origin), `_triangulate` (row-vector form
`(x − t) @ R`), `apply_correction`'s `move_point`. In C++, `toGtsamPose` turns
the pose around once at the border and GTSAM's `transformFrom` does it after that.

| frame | axes | handled by |
|---|---|---|
| VO / backend world | camera 0's RDF, arbitrary scale | it *is* the world |
| EuRoC ground truth | hall frame, z up | evaluation only: Umeyama's rotation absorbs it |
| camera on the drone | `T_BS` (camera in IMU/body) | evaluation (camera offset `p_BC`); lesson 9 |

Explicit conversions arrive with the IMU and PX4:
- **Lesson 10:** gravity is measured, so the handover rotates the world to z-up and sets metres.
- **PX4 bridge:** PX4 uses NED (local) and FRD (body), ROS uses ENU/FLU. The node
  sending our pose to PX4 converts gravity-aligned world -> NED and camera (RDF) ->
  body (FRD) via the camera mount extrinsics. That conversion belongs in the
  bridge, not in the VO or the backend.

## 25. Closing the loop (8.5b): pose only, and snap every rotation

After every keyframe the backend accepted, `MonocularVO.apply_correction` slides
the whole frontend (pose, landmarks, keyframe and anchor poses) so its current
camera lands on the backend's optimized pose: one rigid correction, so the
camera still sees every landmark where it did. MH_01, scored like the open loop
(split at frame 1135, one Sim(3) per part):

```
                        open loop   closed: pose only   closed: + backend landmarks (>= 8 kf)
frontend, every frame    0.235 m        0.093 m              0.153 m
backend smoothed         0.128 m        0.075 m              0.132 m
tracking lost             yes (1135)     never                never
```
(Experiments with the snap in Python. The final code, snap in C++, pose only:
frontend 0.127 m, backend smoothed 0.103 m, 0 refused. A tiny numerical change
alters which frames become keyframes, so single runs differ by a few cm: compare
configurations by clear gaps, or over several sequences, not by the third decimal.)
One alignment over the whole (now unbroken) flight gives 0.262 m: the two halves'
scales differ ~8 %. Monocular scale drift, which the IMU fixes (lesson 9); the open
loop hid it behind its restart.

**Don't copy the backend's landmarks (yet).** Right after the bootstrap the backend
has two views 0.15 s apart, which barely fix a landmark's depth: its values moved
a median 3.3 units from the frontend's, were not better, and copying them broke
the backend at frame 43. Later, landmarks seen from only a few close keyframes
have the same problem. Sending only well-observed landmarks needs a per-landmark
observation count from C++.

**Snap rotations at the border.** A rotation is off from exact (`RᵀR = I`) by
~1e-16. In the closed loop the guess `motion.R @ anchor.R` multiplies two matrices
whose errors are the same (the frontend's keyframe pose IS the backend's), the
backend keeps the result, and it becomes the next anchor: the error doubled every
keyframe until `checkPose` rejected it (1.5e-6 at frame 167). GTSAM's `Pose3`
constructor keeps a matrix as given, so `toGtsamPose` now snaps R to the nearest
exact rotation (`Rot3::ClosestTo`, an SVD) after `checkPose` accepts it.
