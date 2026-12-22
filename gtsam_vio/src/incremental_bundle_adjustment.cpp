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

  // Constructor: creates the fixed-lag smoother (window lag_s) and the three noise
  // models every factor uses (Huber pixel noise, X(0) anchor, baseline scale).
  IncrementalBundleAdjustment::IncrementalBundleAdjustment(gtsam::Cal3_S2::shared_ptr K, double lag_s)
      : smoother_(lag_s, makeIsam2Params()),
        K_(std::move(K)),
        pixel_noise_(gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Huber::Create(VioConstants::kHuberK), gtsam::noiseModel::Isotropic::Sigma(2, VioConstants::kPixelSigma))),
        anchor_noise_(gtsam::noiseModel::Isotropic::Sigma(6, VioConstants::kAnchorPriorSigma)),
        scale_noise_(gtsam::noiseModel::Isotropic::Sigma(1, VioConstants::kScaleAnchorSigma))
  {
  }

  // First update: X(0), X(1), the bootstrap landmarks and their projection factors,
  // plus the gauge (prior on X(0), range X(0)-X(1)). Fills the three bags, one update().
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

  // Adds keyframe k's pose X(k) with one projection factor per observation of a landmark
  // already in the graph, and refreshes those landmarks' timestamps. Throws, adding
  // nothing, if fewer than kMinKeyframeObservations such observations.
  std::size_t IncrementalBundleAdjustment::addPose(
      std::size_t keyframe, double t, const gtsam::Pose3 &pose_guess,
      const std::vector<Observation> &observations)
  {
    if (!initialized_)
    {
      throw std::logic_error("Call initialize() before addPose()");
    }
    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;
    gtsam::FixedLagSmoother::KeyTimestampMap new_timestamps;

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

  // Adds the LandmarkManager's new landmarks: each one not yet in the graph and with
  // >= 2 views from keyframes still in the window gets L(id), timestamp t and one
  // factor per such view. One update() for all of them. Returns how many were added.
  std::size_t IncrementalBundleAdjustment::addLandmarks(double t, const std::vector<NewLandmark> &landmarks)
  {
    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;
    gtsam::FixedLagSmoother::KeyTimestampMap new_timestamps;
    std::size_t added = 0;

    for (const NewLandmark &landmark : landmarks)
    {
      if (hasLandmark(landmark.id))
        continue;

      std::vector<Observation> usable;
      for (const Observation &obs : landmark.observations)
      {
        if (hasPose(obs.keyframe))
          usable.push_back(obs);
      }
      if (usable.size() < 2)
        continue;
      new_values.insert(L(landmark.id), landmark.position);
      new_timestamps[L(landmark.id)] = t;
      for (const Observation &obs : usable)
      {
        new_factors.emplace_shared<ProjectionFactor>(
            obs.pixel, pixel_noise_, X(obs.keyframe), L(obs.landmark),
            K_);
      }
      landmarks_.insert(landmark.id);
      ++added;
    }
    if (added > 0)
      update(new_factors, new_values, new_timestamps);

    return added;
  }

  // Runs `iterations` extra smoother steps with no new data, to converge further.
  void IncrementalBundleAdjustment::refine(std::size_t iterations)
  {
    for (std::size_t i = 0; i < iterations; ++i)
    {
      smoother_.update(); // no new data: one more linearization step
    }
  }

  // The only place data reaches the smoother: hands over the three bags (and the slots
  // of factors to remove), then removes from landmarks_ every landmark the smoother
  // has marginalized.
  void IncrementalBundleAdjustment::update(const gtsam::NonlinearFactorGraph &new_factors,
                                           const gtsam::Values &new_values,
                                           const gtsam::FixedLagSmoother::KeyTimestampMap &new_timestamps,
                                           const gtsam::FactorIndices &factors_to_remove)
  {
    smoother_.update(new_factors, new_values, new_timestamps, factors_to_remove);
    // Marginalized landmarks are gone: later observations of them must be skipped.
    const gtsam::Values &in_window = smoother_.getLinearizationPoint();
    for (auto it = landmarks_.begin(); it != landmarks_.end();)
    {
      it = in_window.exists(L(*it)) ? std::next(it) : landmarks_.erase(it);
    }
  }

  // True if X(keyframe) is still in the window.
  bool IncrementalBundleAdjustment::hasPose(std::size_t keyframe) const
  {
    return smoother_.getLinearizationPoint().exists(X(keyframe));
  }

  // Counts the pose keys ('x') in the window.
  std::size_t IncrementalBundleAdjustment::numPoses() const
  {
    std::size_t count = 0;
    for (const gtsam::Key key : smoother_.getLinearizationPoint().keys())
    {
      count += gtsam::Symbol(key).chr() == 'x' ? 1 : 0;
    }
    return count;
  }

  // Current best estimate of X(keyframe). Throws if it is not in the window.
  gtsam::Pose3 IncrementalBundleAdjustment::pose(std::size_t keyframe) const
  {
    return smoother_.calculateEstimate<gtsam::Pose3>(X(keyframe));
  }

  // Current best estimate of L(landmark). Throws if it is not in the window.
  gtsam::Point3 IncrementalBundleAdjustment::landmark(std::size_t landmark) const
  {
    return smoother_.calculateEstimate<gtsam::Point3>(L(landmark));
  }

  // Returns the observation behind every projection factor whose raw pixel error
  // at the current estimate exceeds threshold_px. Changes nothing.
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
            projection->measured()                     // the measured pixel
        });
      }
    }

    return outliers;
  }

  // Removes keyframe k's projection factors with pixel error above threshold_px:
  // collects their slot indices, then one update() with them as factors_to_remove.
  std::vector<Observation> IncrementalBundleAdjustment::removeOutliersOf(std::size_t keyframe, double threshold_px)
  {
    std::vector<Observation> removed;
    gtsam::FactorIndices slots;

    const gtsam::Values estimate = smoother_.calculateEstimate();
    const gtsam::NonlinearFactorGraph &factors = smoother_.getFactors();

    for (std::size_t slot = 0; slot < factors.size(); ++slot)
    {
      // 1. Only projection factors (an empty slot casts to nullptr too)
      const auto projection = std::dynamic_pointer_cast<ProjectionFactor>(factors[slot]);
      if (!projection)
      {
        continue;
      }
      // 2. Only this keyframe's factors: key1 is the pose
      if (projection->key1() != X(keyframe))
        continue;
      // 3. Above the gate: remember where it is, and what it was
      if (projection->unwhitenedError(estimate).norm() > threshold_px)
      {
        slots.push_back(slot);
        removed.push_back({keyframe,                                  // keyframe k
                           gtsam::Symbol(projection->key2()).index(), // landmark j of L(j)
                           projection->measured()});                  // the measured pixel
      }
    }
    
    // 4. One update: no new data, just the slots to remove (it also re-optimizes)
    if (!slots.empty())
    {
      update(gtsam::NonlinearFactorGraph(), gtsam::Values(), gtsam::FixedLagSmoother::KeyTimestampMap(), slots);
    }

    return removed;
  }

  // Total cost of all factors at the current estimate.
  double IncrementalBundleAdjustment::error() const
  {
    return smoother_.getFactors().error(smoother_.calculateEstimate());
  }

} // namespace gtsam_vio
