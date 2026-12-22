/**
 * @file vio_core.hpp
 * @brief The backend's single entry point: one call per keyframe.
 *
 * Lesson 8.3. Owns the IncrementalBundleAdjustment (the smoother) and the
 * LandmarkManager (the waiting room for new tracks) and runs the per-keyframe
 * pipeline in the only correct order:
 *
 *   1. split the keyframe's observations: landmarks in the graph | other tracks
 *   2. addPose() with the known ones                 -> X(k) optimized
 *   2b. removeOutliersOf(k)                          -> X(k)'s wrong matches removed
 *   3. updateTracks() with the others and pose(k)    -> tracks ready to triangulate
 *   4. addLandmarks() with those                     -> new L(j) in the graph
 *
 * Poses are camera -> world (GTSAM convention) throughout; the conversion from
 * the frontend's world -> camera happens at the Python boundary (lesson 8.4).
 * Pure GTSAM: no ROS, like the thesis' FusionCore.
 */
#pragma once

#include <cstddef>
#include <map>
#include <vector>

#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/Pose3.h>

#include "gtsam_vio/incremental_bundle_adjustment.hpp"
#include "gtsam_vio/landmark_manager.hpp"
#include "gtsam_vio/types.hpp"
#include "gtsam_vio/vio_params.hpp"

namespace gtsam_vio
{

  /// What one addKeyframe() call did, for logging and tests.
  struct KeyframeStats
  {
    std::size_t observations_used{0}; ///< Projection factors added to X(k) (known landmarks).
    std::size_t landmarks_created{0}; ///< New landmarks added to the graph.
    std::size_t outliers_removed{0};  ///< Keyframe k's factors removed by the gate (lesson 8.3b).
  };

  /**
   * @brief Monocular visual odometry backend: smoother + landmark creation.
   *
   * @par Usage
   * @code
   *   VioCore core(K);
   *   core.initialize(t0, T_wc0, t1, T_wc1, bootstrap_landmarks, observations_of_keyframes_0_and_1);
   *   core.addKeyframe(2, t2, pnp_pose_2, observations_of_keyframe_2);   // all of its tracks
   *   core.backend().pose(2);                                            // optimized estimate
   * @endcode
   */
  class VioCore
  {
  public:
    /**
     * @param K Pinhole calibration.
     * @param lag_s Smoother window length [s].
     */
    explicit VioCore(gtsam::Cal3_S2::shared_ptr K, double lag_s = VioConstants::kSmootherLagSec);

    /**
     * @brief Bootstrap: initializes the smoother, then hands keyframes 0 and 1's
     *        tracks that are NOT bootstrap landmarks to the LandmarkManager, so
     *        their first sightings count towards parallax.
     *
     * @param observations All observations of keyframes 0 and 1, every track.
     * @throws std::logic_error If called twice.
     */
    void initialize(double t0, const gtsam::Pose3 & T_wc0, double t1, const gtsam::Pose3 & T_wc1,
                    const std::map<std::size_t, gtsam::Point3> & landmark_guesses,
                    const std::vector<Observation> & observations);

    /**
     * @brief Runs the per-keyframe pipeline (steps 1-4 in the file comment).
     *
     * @param keyframe Index k (key X(k)); increasing.
     * @param t Time of the keyframe [s]; increasing.
     * @param pose_guess Initial value of X(k) (the frontend's PnP pose, camera -> world).
     * @param observations All of this keyframe's tracked features, known or not.
     * @throws std::logic_error If not initialized.
     * @throws std::runtime_error If too few observations of known landmarks
     *         (from addPose()); nothing is changed in that case.
     */
    KeyframeStats addKeyframe(std::size_t keyframe, double t, const gtsam::Pose3 & pose_guess,
                              const std::vector<Observation> & observations);

    /// Read-only access to the smoother: pose(), landmark(), hasPose(), findOutliers(), ...
    const IncrementalBundleAdjustment & backend() const { return ba_; }

    /// Read-only access to the waiting room: isPending(), numPending().
    const LandmarkManager & landmarkManager() const { return manager_; }

  private:
    /// A keyframe's observations, split by whether their landmark is in the graph.
    struct SplitObservations
    {
      std::vector<Observation> known;   ///< Landmark in the graph -> addPose().
      std::vector<Observation> unknown; ///< Not (yet) a landmark  -> updateTracks().
    };

    /// Splits `observations` with ba_.hasLandmark().
    SplitObservations splitObservations(const std::vector<Observation> & observations) const;

    IncrementalBundleAdjustment ba_; ///< Smoother: poses, landmarks, factors.
    LandmarkManager manager_;        ///< Tracks waiting for parallax.
  };

} // namespace gtsam_vio
