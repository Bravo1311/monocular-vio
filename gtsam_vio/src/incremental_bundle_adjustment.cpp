#include "gtsam_vio/incremental_bundle_adjustment.hpp"

#include <stdexcept>
#include <string>

#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/sam/RangeFactor.h>
#include <gtsam/slam/ProjectionFactor.h>

#include "gtsam_vio/vio_params.hpp"

namespace gtsam_vio
{

  namespace
  {

    /// ISAM2 settings: relinearize any variable whose last update exceeded the
    /// threshold, checking at every update (cheap enough at keyframe rate).
    gtsam::ISAM2Params makeIsam2Params()
    {
      gtsam::ISAM2Params params;
      params.relinearizeThreshold = VioConstants::kRelinearizeThreshold;
      params.relinearizeSkip = VioConstants::kRelinearizeSkip;
      return params;
    }

  } // namespace

  using ProjectionFactor = gtsam::GenericProjectionFactor<gtsam::Pose3, gtsam::Point3, gtsam::Cal3_S2>;

  IncrementalBundleAdjustment::IncrementalBundleAdjustment(gtsam::Cal3_S2::shared_ptr K)
      : isam_(makeIsam2Params()),
        K_(std::move(K)),
        pixel_noise_(gtsam::noiseModel::Isotropic::Sigma(2, VioConstants::kPixelSigma)),
        anchor_noise_(gtsam::noiseModel::Isotropic::Sigma(6, VioConstants::kAnchorPriorSigma)),
        scale_noise_(gtsam::noiseModel::Isotropic::Sigma(1, VioConstants::kScaleAnchorSigma))
  {
  }

  void IncrementalBundleAdjustment::initialize(
      const gtsam::Pose3 &T_wc0, const gtsam::Pose3 &T_wc1,
      const std::map<std::size_t, gtsam::Point3> &landmark_guesses,
      const std::vector<Observation> &observations)
  {
    if (initialized_)
    {
      throw std::logic_error("IncrementalBundleAdjustment is already initialized");
    }
    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;

    // 1. The bootstrap pair: values + stiff priors (fix position, orientation, scale)
    new_values.insert(X(0), T_wc0);
    new_values.insert(X(1), T_wc1);
    // Gauge: exactly 7 DOF.
    // X(0) fully (6 DOF): defines the origin and the axes.
    new_factors.addPrior(X(0), T_wc0, anchor_noise_);
    // Baseline length (1 DOF): defines the unit of length. X(1)'s direction and
    // rotation stay free, so later keyframes can correct the bootstrap pose.
    const double baseline = (T_wc1.translation() - T_wc0.translation()).norm();
    new_factors.emplace_shared<gtsam::RangeFactor<gtsam::Pose3, gtsam::Pose3>>(
        X(0), X(1), baseline, scale_noise_);

    // 2. The landmarks: value + remember which ones exist
    for (const auto &[j, position] : landmark_guesses)
    {
      new_values.insert(L(j), position);
      landmarks_.insert(j);
    }

    // 3. One projection factor per observation of a landmark we just added
    for (const Observation &obs : observations)
    {
      if (hasLandmark(obs.landmark))
      {
        new_factors.emplace_shared<ProjectionFactor>(
            obs.pixel, pixel_noise_, X(obs.keyframe), L(obs.landmark), K_);
      }
    }

    // 4. Hand everything to ISAM2 in one update
    isam_.update(new_factors, new_values);
    initialized_ = true;
  }

  std::size_t IncrementalBundleAdjustment::addKeyframe(
      std::size_t keyframe, const gtsam::Pose3 &pose_guess,
      const std::vector<Observation> &observations)
  {
    if (!initialized_)
    {
      throw std::logic_error("Call initialize() before addKeyframe()");
    }
    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;

    // 1. Factors only for landmarks ISAM2 already knows
    std::size_t added = 0;
    for (const Observation &obs : observations)
    {
      if (hasLandmark(obs.landmark))
      {
        new_factors.emplace_shared<ProjectionFactor>(
            obs.pixel, pixel_noise_, X(keyframe), L(obs.landmark), K_);
        ++added;
      }
    }

    // 2. Too few: refuse BEFORE touching ISAM2, so nothing is added
    if (added < VioConstants::kMinKeyframeObservations)
    {
      throw std::runtime_error("Keyframe " + std::to_string(keyframe) + ": only " +
                               std::to_string(added) + " usable observations");
    }

    // 3. Only the new pose is a new variable; its landmarks are already inside ISAM2
    new_values.insert(X(keyframe), pose_guess);
    isam_.update(new_factors, new_values);
    return added;
  }

  void IncrementalBundleAdjustment::refine(std::size_t iterations)
  {
    for (std::size_t i = 0; i < iterations; ++i)
    {
      isam_.update(); // no new data: one more linearization step
    }
  }

  gtsam::Pose3 IncrementalBundleAdjustment::pose(std::size_t keyframe) const
  {
    return isam_.calculateEstimate<gtsam::Pose3>(X(keyframe));
  }

  gtsam::Point3 IncrementalBundleAdjustment::landmark(std::size_t landmark) const
  {
    return isam_.calculateEstimate<gtsam::Point3>(L(landmark));
  }

  double IncrementalBundleAdjustment::error() const
  {
    return isam_.getFactorsUnsafe().error(isam_.calculateEstimate());
  }

} // namespace gtsam_vio
