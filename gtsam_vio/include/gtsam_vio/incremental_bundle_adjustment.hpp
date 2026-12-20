/**
 * @file incremental_bundle_adjustment.hpp
 * @brief Keyframe-by-keyframe bundle adjustment with ISAM2.
 *
 * Lesson 7.2. The factor graph is the usual bundle-adjustment graph (one
 * projection factor per observation, priors anchoring the gauge); what is
 * incremental is how it is fed: each call hands ISAM2 only the new factors and
 * new variables, and ISAM2 updates its existing solution.
 *
 * Simplification for this lesson: landmarks enter the graph only at
 * initialization (those seen by both bootstrap keyframes). Observations of any
 * other landmark are skipped. Adding landmarks later, once two keyframes have
 * seen them, is the job of the LandmarkManager (lesson 8.1).
 */
#pragma once

#include <cstddef>
#include <map>
#include <set>
#include <vector>

#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/ISAM2.h>

#include "gtsam_vio/types.hpp"

namespace gtsam_vio
{

  /**
   * @brief Incremental bundle adjustment over keyframes 0, 1, 2, ...
   *
   * Keyframe k has key X(k) (Pose3, camera -> world); landmark j has key L(j).
   *
   * @par Usage
   * @code
   *   IncrementalBundleAdjustment ba(K);
   *   ba.initialize(T_wc0, T_wc1, landmark_guesses, observations_of_keyframes_0_and_1);
   *   ba.addKeyframe(2, pose_guess_2, observations_of_keyframe_2);
   *   ba.addKeyframe(3, ...);
   *   ba.pose(3);   // current estimate
   * @endcode
   */
  class IncrementalBundleAdjustment
  {
  public:
    /// Creates the ISAM2 solver (see the constructor for its parameters).
    explicit IncrementalBundleAdjustment(gtsam::Cal3_S2::shared_ptr K);

    /**
     * @brief First update: the bootstrap pair and the landmarks it saw.
     *
     * Adds X(0) = T_wc0 and X(1) = T_wc1 and fixes the 7 gauge degrees of freedom
     * of monocular bundle adjustment, and nothing more (lesson 7.3):
     * - a prior on X(0) (sigma VioConstants::kAnchorPriorSigma): position and orientation, 6 DOF;
     * - a range factor between X(0) and X(1) whose measurement is the distance
     *   between T_wc0 and T_wc1 (sigma VioConstants::kScaleAnchorSigma): scale, 1 DOF.
     * X(1)'s direction and orientation stay free, so an imperfect bootstrap
     * (essential-matrix) pose gets corrected by later keyframes.
     *
     * adds L(j) for every entry of landmark_guesses; adds one projection factor
     * per observation whose landmark is in landmark_guesses. Then one ISAM2 update.
     *
     * @param T_wc0, T_wc1 Bootstrap keyframe poses (camera -> world).
     * @param landmark_guesses Initial position of each landmark to add, by index.
     * @param observations Observations of keyframes 0 and 1.
     * @throws std::logic_error If called twice.
     */
    void initialize(const gtsam::Pose3 & T_wc0, const gtsam::Pose3 & T_wc1,
                    const std::map<std::size_t, gtsam::Point3> & landmark_guesses,
                    const std::vector<Observation> & observations);

    /**
     * @brief Adds one keyframe and its observations of landmarks already in the graph.
     *
     * Observations of landmarks not in the graph are skipped. If fewer than
     * VioConstants::kMinKeyframeObservations remain, nothing is added and an
     * exception is thrown (a pose with too few factors is undetermined, and
     * ISAM2 would fail with an indeterminant linear system).
     *
     * @param keyframe Index k of the new keyframe (key X(k)).
     * @param pose_guess Initial value of X(k), e.g. the frontend's PnP pose.
     * @param observations Observations of this keyframe.
     * @return Number of projection factors added.
     * @throws std::logic_error If not initialized.
     * @throws std::runtime_error If too few usable observations.
     */
    std::size_t addKeyframe(std::size_t keyframe, const gtsam::Pose3 & pose_guess,
                            const std::vector<Observation> & observations);

    /**
     * @brief Runs `iterations` extra ISAM2 updates without new data.
     *
     * One update() is one linearization step, not a full solve. Extra empty
     * updates let the estimate converge further (e.g. after the last keyframe).
     */
    void refine(std::size_t iterations);

    /// Current estimate of X(keyframe). Throws if the keyframe is not in the graph.
    gtsam::Pose3 pose(std::size_t keyframe) const;

    /// Current estimate of L(landmark). Throws if the landmark is not in the graph.
    gtsam::Point3 landmark(std::size_t landmark) const;

    /// True if L(landmark) is in the graph.
    bool hasLandmark(std::size_t landmark) const { return landmarks_.count(landmark) > 0; }

    /// Number of landmarks in the graph.
    std::size_t numLandmarks() const { return landmarks_.size(); }

    /// Total graph error 0.5 * sum((residual / sigma)^2) at the current estimate.
    double error() const;

    bool isInitialized() const { return initialized_; }

  private:
    gtsam::ISAM2 isam_;                  ///< The incremental solver; owns the graph and the estimate.
    gtsam::Cal3_S2::shared_ptr K_;       ///< Calibration shared by all projection factors.
    gtsam::SharedNoiseModel pixel_noise_; ///< Isotropic VioConstants::kPixelSigma, 2D.
    gtsam::SharedNoiseModel anchor_noise_; ///< Isotropic VioConstants::kAnchorPriorSigma, 6D.
    gtsam::SharedNoiseModel scale_noise_;  ///< Isotropic VioConstants::kScaleAnchorSigma, 1D.
    std::set<std::size_t> landmarks_;    ///< Landmark indices that have an L(j) in the graph.
    bool initialized_{false};
  };

} // namespace gtsam_vio
