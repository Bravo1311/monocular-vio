/**
 * @file incremental_bundle_adjustment.hpp
 * @brief Keyframe-by-keyframe bundle adjustment in a fixed-lag window (ISAM2 underneath).
 *
 * Lesson 7.4: the solver is gtsam::IncrementalFixedLagSmoother, as in the thesis
 * gtsam_fusion package. Every variable carries a timestamp; variables whose
 * timestamp is older than (newest timestamp - lag) are marginalized, so the
 * graph stays bounded. Timestamp rules:
 * - a pose X(k): the time of keyframe k;
 * - a landmark L(j): the time it was LAST SEEN, refreshed on every observation.
 *   (A landmark keyed by its creation time would be marginalized while the
 *   camera still sees it.)
 *
 * Lesson 7.2. The factor graph is the usual bundle-adjustment graph (one
 * projection factor per observation, priors anchoring the gauge); what is
 * incremental is how it is fed: each call hands ISAM2 only the new factors and
 * new variables, and ISAM2 updates its existing solution.
 *
 * Landmarks enter the graph at initialization (those seen by both bootstrap
 * keyframes) and later through addLandmarks(), fed by the LandmarkManager
 * (lessons 8.1, 8.2). addPose() only uses observations of landmarks that
 * are already in the graph; the caller sends the others to the LandmarkManager.
 */
#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/IncrementalFixedLagSmoother.h>

#include "gtsam_vio/imu_preintegration.hpp"
#include "gtsam_vio/landmark_manager.hpp"
#include "gtsam_vio/types.hpp"
#include "gtsam_vio/vio_params.hpp"

namespace gtsam_vio
{

  /**
   * @brief Incremental bundle adjustment over keyframes 0, 1, 2, ...
   *
   * Keyframe k has key X(k) (Pose3, camera -> world); landmark j has key L(j).
   *
   * @par Usage
   * @code
   *   IncrementalBundleAdjustment ba(K);               // window VioConstants::kSmootherLagSec
   *   ba.initialize(t0, T_wc0, t1, T_wc1, landmark_guesses, observations_of_keyframes_0_and_1);
   *   ba.addPose(2, t2, pose_guess_2, observations_of_keyframe_2);
   *   ba.addPose(3, ...);
   *   ba.pose(3);   // current estimate
   * @endcode
   */
  class IncrementalBundleAdjustment
  {
  public:
    /**
     * @brief Creates the fixed-lag smoother.
     * @param K Pinhole calibration.
     * @param lag_s Window length [s].
     * @param imu_noise IMU noise (lesson 9.3). Given: visual-inertial, initialize()
     *        and addPose() then require their IMU parts. Omitted: vision only.
     */
    explicit IncrementalBundleAdjustment(gtsam::Cal3_S2::shared_ptr K,
                                         double lag_s = VioConstants::kSmootherLagSec,
                                         std::optional<ImuNoiseParams> imu_noise = std::nullopt);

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
     * Timestamps: X(0) at t0, X(1) at t1, every landmark at t1 (last seen by keyframe 1).
     *
     * @param t0, t1 Times of the bootstrap keyframes [s].
     * @param T_wc0, T_wc1 Bootstrap keyframe poses (camera -> world).
     * @param landmark_guesses Initial position of each landmark to add, by index.
     * @param observations Observations of keyframes 0 and 1.
     * @param imu Visual-inertial only (lesson 9.3): adds V(0), V(1), B(0), B(1), priors
     *        on V(0) and B(0) (kVelocityPriorSigma, kAccel/GyroBiasPriorSigma), the
     *        ImuFactor 0 -> 1 and the bias random walk B(0) -> B(1). The world must be
     *        z-up and metric (oracle init until lesson 10).
     * @throws std::logic_error If called twice, or imu does not match the constructor's mode.
     */
    void initialize(double t0, const gtsam::Pose3 & T_wc0, double t1, const gtsam::Pose3 & T_wc1,
                    const std::map<std::size_t, gtsam::Point3> & landmark_guesses,
                    const std::vector<Observation> & observations,
                    const std::optional<ImuBootstrap> & imu = std::nullopt);

    /**
     * @brief Adds one keyframe and its observations of landmarks already in the graph.
     *
     * Observations of landmarks not in the graph are skipped. If fewer than
     * VioConstants::kMinKeyframeObservations remain, nothing is added and an
     * exception is thrown (a pose with too few factors is undetermined, and
     * ISAM2 would fail with an indeterminant linear system).
     *
     * Timestamps: X(k) at t, and every landmark it observes refreshed to t.
     *
     * @param keyframe Index k of the new keyframe (key X(k)).
     * @param t Time of the keyframe [s]; must not decrease.
     * @param pose_guess Initial value of X(k), e.g. the frontend's PnP pose.
     * @param observations Observations of this keyframe.
     * @param imu Visual-inertial only (lesson 9.3): adds V(k) and B(k) (timestamps t),
     *        the ImuFactor X(k-1), V(k-1) -> X(k), V(k) with bias B(k-1), and the bias
     *        random walk B(k-1) -> B(k) (sigma random_walk * sqrt(dt)).
     * @return Number of projection factors added.
     * @throws std::logic_error If not initialized, imu does not match the constructor's
     *         mode, or (visual-inertial) X(k-1) is not in the window.
     * @throws std::runtime_error If too few usable observations.
     */
    std::size_t addPose(std::size_t keyframe, double t, const gtsam::Pose3 & pose_guess,
                        const std::vector<Observation> & observations,
                        const std::optional<ImuStep> & imu = std::nullopt);

    /**
     * @brief Adds landmarks created by the LandmarkManager, with their observations.
     *
     * For each NewLandmark:
     * - skipped if L(id) is already in the graph;
     * - only observations from keyframes still in the window (hasPose) are used:
     *   a factor on a marginalized pose would reference a key the smoother no
     *   longer has;
     * - skipped if fewer than 2 such observations remain: one ray does not fix a
     *   point (3 unknowns, 2 equations), and ISAM2 would throw;
     * - otherwise L(id) = position, timestamp t, one projection factor per
     *   usable observation.
     * One smoother update for all of them (none if nothing was added).
     *
     * @param t Time of the current keyframe [s] (the landmarks were just seen).
     * @param landmarks Output of LandmarkManager::updateTracks().
     * @return Number of landmarks added.
     */
    std::size_t addLandmarks(double t, const std::vector<NewLandmark> & landmarks);

    /**
     * @brief Runs `iterations` extra ISAM2 updates without new data.
     *
     * One update() is one linearization step, not a full solve. Extra empty
     * updates let the estimate converge further (e.g. after the last keyframe).
     */
    void refine(std::size_t iterations);

    /// True if X(keyframe) is in the window (added and not yet marginalized).
    bool hasPose(std::size_t keyframe) const;

    /// Number of poses in the window.
    std::size_t numPoses() const;

    /// Current estimate of X(keyframe). Throws if the keyframe is not in the graph.
    gtsam::Pose3 pose(std::size_t keyframe) const;

    /// Current estimate of L(landmark). Throws if the landmark is not in the graph.
    gtsam::Point3 landmark(std::size_t landmark) const;
    /// True if constructed with IMU noise (visual-inertial).
    bool hasImu() const { return imu_noise_.has_value(); }
    /// Current estimate of V(keyframe) [m/s, world]. Throws if not in the graph.
    gtsam::Vector3 velocity(std::size_t keyframe) const;
    /// Current estimate of B(keyframe). Throws if not in the graph.
    gtsam::imuBias::ConstantBias bias(std::size_t keyframe) const;

    /// True if L(landmark) is in the window (added and not yet marginalized).
    bool hasLandmark(std::size_t landmark) const { return landmarks_.count(landmark) > 0; }

    /// Number of landmarks in the window.
    std::size_t numLandmarks() const { return landmarks_.size(); }

    /**
     * @brief Projection factors in the window whose pixel error exceeds a threshold.
     *
     * Evaluates every projection factor at the current estimate and returns the
     * observation it encodes (keyframe, landmark, measured pixel) if the
     * reprojection error |project(X, L) - measured| is above `threshold_px`.
     * Lesson 7.5. Lists only, changes nothing; removeOutliersOf() removes.
     *
     * @param threshold_px Pixel error above which a factor is an outlier [px].
     */
    std::vector<Observation> findOutliers(double threshold_px = VioConstants::kOutlierThresholdPx) const;

    /**
     * @brief Removes keyframe k's projection factors whose pixel error exceeds a threshold.
     *
     * Call right after addPose(k) (lesson 8.3b, docs/concepts.md §20): wrong
     * matches only enter with the newest keyframe, and at that moment the rest
     * of the window has settled. Only factors on X(keyframe) are judged, so a
     * landmark never drops below its own earlier views. The removal is one
     * smoother update (factors passed by slot index), which also re-optimizes.
     *
     * @param keyframe Index k of the keyframe whose factors are checked.
     * @param threshold_px Pixel error above which a factor is removed [px].
     * @return The removed observations (keyframe, landmark, measured pixel).
     */
    std::vector<Observation> removeOutliersOf(std::size_t keyframe,
                                              double threshold_px = VioConstants::kGatePx);

    /// Total graph error 0.5 * sum((residual / sigma)^2) at the current estimate.
    double error() const;

    /// True once initialize() has run.
    bool isInitialized() const { return initialized_; }

  private:
    /**
     * @brief Hands new factors, values and timestamps (and factors to remove, by
     *        slot index) to the smoother, then forgets landmarks that the
     *        smoother has marginalized.
     */
    void update(const gtsam::NonlinearFactorGraph & new_factors, const gtsam::Values & new_values,
                const gtsam::FixedLagSmoother::KeyTimestampMap & new_timestamps,
                const gtsam::FactorIndices & factors_to_remove = gtsam::FactorIndices());

    gtsam::IncrementalFixedLagSmoother smoother_; ///< ISAM2 + fixed-lag marginalization; owns graph and estimate.
    gtsam::Cal3_S2::shared_ptr K_;       ///< Calibration shared by all projection factors.
    gtsam::SharedNoiseModel pixel_noise_; ///< 2D, kPixelSigma, Huber-robust with kHuberK (lesson 7.5).
    gtsam::SharedNoiseModel anchor_noise_; ///< Isotropic VioConstants::kAnchorPriorSigma, 6D.
    gtsam::SharedNoiseModel scale_noise_;  ///< Isotropic VioConstants::kScaleAnchorSigma, 1D.
    std::set<std::size_t> landmarks_;    ///< Landmark indices that have an L(j) in the window.
    std::optional<ImuNoiseParams> imu_noise_; ///< Set: visual-inertial (lesson 9.3).

    /// Bias random walk over dt: sigma = random_walk * sqrt(dt), accelerometer then gyroscope.
    gtsam::SharedNoiseModel biasWalkNoise(double dt) const;
    bool initialized_{false};
  };

} // namespace gtsam_vio
