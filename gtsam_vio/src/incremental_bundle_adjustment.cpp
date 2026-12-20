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
    /// findUnusedFactorSlots: reuse the slots of factors removed by
    /// marginalization (IncrementalFixedLagSmoother's own default; thesis
    /// makeIsam2Params does the same).
    gtsam::ISAM2Params makeIsam2Params()
    {
      gtsam::ISAM2Params params;
      params.findUnusedFactorSlots = true;
      params.relinearizeThreshold = VioConstants::kRelinearizeThreshold;
      params.relinearizeSkip = VioConstants::kRelinearizeSkip;
      return params;
    }

  } // namespace

  using ProjectionFactor = gtsam::GenericProjectionFactor<gtsam::Pose3, gtsam::Point3, gtsam::Cal3_S2>;

  IncrementalBundleAdjustment::IncrementalBundleAdjustment(gtsam::Cal3_S2::shared_ptr K, double lag_s)
      : smoother_(lag_s, makeIsam2Params()),
        K_(std::move(K)),
        pixel_noise_(gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Huber::Create(VioConstants::kHuberK), gtsam::noiseModel::Isotropic::Sigma(2, VioConstants::kPixelSigma))),
        anchor_noise_(gtsam::noiseModel::Isotropic::Sigma(6, VioConstants::kAnchorPriorSigma)),
        scale_noise_(gtsam::noiseModel::Isotropic::Sigma(1, VioConstants::kScaleAnchorSigma))
  {
  }

  void IncrementalBundleAdjustment::initialize(
      double t0, const gtsam::Pose3 &T_wc0, double t1, const gtsam::Pose3 &T_wc1,
      const std::map<std::size_t, gtsam::Point3> &landmark_guesses,
      const std::vector<Observation> &observations)
  {
    if (initialized_)
    {
      throw std::logic_error("IncrementalBundleAdjustment is already initialized");
    }
    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;
    gtsam::FixedLagSmoother::KeyTimestampMap new_timestamps;

    // 1. The bootstrap pair: values + stiff priors (fix position, orientation, scale)
    new_values.insert(X(0), T_wc0);
    new_values.insert(X(1), T_wc1);
    new_timestamps[X(0)] = t0;
    new_timestamps[X(1)] = t1;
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
      new_timestamps[L(j)] = t1;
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

    // 4. Hand everything to the smoother in one update
    update(new_factors, new_values, new_timestamps);
    initialized_ = true;
  }

  std::size_t IncrementalBundleAdjustment::addKeyframe(
      std::size_t keyframe, double t, const gtsam::Pose3 &pose_guess,
      const std::vector<Observation> &observations)
  {
    if (!initialized_)
    {
      throw std::logic_error("Call initialize() before addKeyframe()");
    }
    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;
    gtsam::FixedLagSmoother::KeyTimestampMap new_timestamps;

    // YOUR IMPLEMENTATION (lesson 7.4)
    // - X(keyframe) gets timestamp t;
    // - every landmark this keyframe observes gets its timestamp REFRESHED to t
    //   (a key that is already in the smoother may appear in new_timestamps:
    //   that moves its timestamp forward without re-inserting the variable).

    // 1. Factors only for landmarks ISAM2 already knows
    std::size_t added = 0;
    for (const Observation &obs : observations)
    {
      if (hasLandmark(obs.landmark))
      {
        new_factors.emplace_shared<ProjectionFactor>(
            obs.pixel, pixel_noise_, X(keyframe), L(obs.landmark), K_);
        new_timestamps[L(obs.landmark)] = t;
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
    new_timestamps[X(keyframe)] = t;
    update(new_factors, new_values, new_timestamps);
    return added;
  }

  std::size_t IncrementalBundleAdjustment::addLandmarks(double t, const std::vector<NewLandmark> & landmarks)
  {
    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;
    gtsam::FixedLagSmoother::KeyTimestampMap new_timestamps;
    std::size_t added = 0;

    // YOUR IMPLEMENTATION (lesson 8.2)
    // For each landmark in `landmarks`:
    // 1. Skip it if hasLandmark(landmark.id).
    // 2. Keep only its observations whose keyframe is still in the window (hasPose()).
    // 3. Fewer than 2 left -> skip it.
    // 4. Otherwise: insert L(id) = position into new_values, give it timestamp t,
    //    add one ProjectionFactor per kept observation (same as in addKeyframe),
    //    record the id in landmarks_ and count it.
    // Finally: if anything was added, call update(new_factors, new_values, new_timestamps).
    // Return the count.
    (void)t;
    (void)landmarks;

    return added;
  }

  void IncrementalBundleAdjustment::refine(std::size_t iterations)
  {
    for (std::size_t i = 0; i < iterations; ++i)
    {
      smoother_.update(); // no new data: one more linearization step
    }
  }

  void IncrementalBundleAdjustment::update(const gtsam::NonlinearFactorGraph &new_factors,
                                           const gtsam::Values &new_values,
                                           const gtsam::FixedLagSmoother::KeyTimestampMap &new_timestamps)
  {
    smoother_.update(new_factors, new_values, new_timestamps);
    // Marginalized landmarks are gone: later observations of them must be skipped.
    const gtsam::Values &in_window = smoother_.getLinearizationPoint();
    for (auto it = landmarks_.begin(); it != landmarks_.end();)
    {
      it = in_window.exists(L(*it)) ? std::next(it) : landmarks_.erase(it);
    }
  }

  bool IncrementalBundleAdjustment::hasPose(std::size_t keyframe) const
  {
    return smoother_.getLinearizationPoint().exists(X(keyframe));
  }

  std::size_t IncrementalBundleAdjustment::numPoses() const
  {
    std::size_t count = 0;
    for (const gtsam::Key key : smoother_.getLinearizationPoint().keys())
    {
      count += gtsam::Symbol(key).chr() == 'x' ? 1 : 0;
    }
    return count;
  }

  gtsam::Pose3 IncrementalBundleAdjustment::pose(std::size_t keyframe) const
  {
    return smoother_.calculateEstimate<gtsam::Pose3>(X(keyframe));
  }

  gtsam::Point3 IncrementalBundleAdjustment::landmark(std::size_t landmark) const
  {
    return smoother_.calculateEstimate<gtsam::Point3>(L(landmark));
  }

  std::vector<Observation> IncrementalBundleAdjustment::findOutliers(double threshold_px) const
  {
    std::vector<Observation> outliers;
    const gtsam::Values estimate = smoother_.calculateEstimate();

    for (const auto &factor : smoother_.getFactors())
    {
      // 1. Empty slot left by marginalization
      if (!factor)
      {
        continue;
      }
      // 2. Only projection factors (not the prior, range factor or marginal priors)
      const auto projection = std::dynamic_pointer_cast<ProjectionFactor>(factor);
      if (!projection)
      {
        continue;
      }
      // 3. Raw pixel error at the current estimate (no sigma, no Huber)
      const double pixel_error = projection->unwhitenedError(estimate).norm();
      // 4. Outlier: report the observation this factor encodes
      if (pixel_error > threshold_px)
      {
        outliers.push_back({
          gtsam::Symbol(projection->key1()).index(), // keyframe k of X(k)
                            gtsam::Symbol(projection->key2()).index(), // landmark j of L(j)
                            projection->measured()                  // the measured pixel
      });
    }
  }

  return outliers;
}

double IncrementalBundleAdjustment::error() const
{
  return smoother_.getFactors().error(smoother_.calculateEstimate());
}

} // namespace gtsam_vio
