#include "gtsam_vio/vio_core.hpp"

#include <stdexcept>
#include <utility>

namespace gtsam_vio
{

  // Constructor: both members share the calibration.
  // Visual-inertial if imu is given: the smoother gets the noise, VioCore the preintegration params.
  VioCore::VioCore(gtsam::Cal3_S2::shared_ptr K, double lag_s, std::optional<ImuConfig> imu)
      : ba_(K, lag_s, imu ? std::optional<ImuNoiseParams>(imu->noise) : std::nullopt),
        manager_(K),
        imu_params_(imu ? makePreintegrationParams(imu->noise, imu->camera_P_imu) : nullptr)
  {
  }

  // Bootstrap: smoother first (it decides which tracks are landmarks), then each
  // bootstrap keyframe's remaining tracks go to the waiting room, oldest first,
  // exactly as addKeyframe() would hand them over.
  void VioCore::initialize(double t0, const gtsam::Pose3 &T_wc0, double t1, const gtsam::Pose3 &T_wc1,
                           const std::map<std::size_t, gtsam::Point3> &landmark_guesses,
                           const std::vector<Observation> &observations, const std::optional<ImuStart> &imu)
  {
    if (imu.has_value() != static_cast<bool>(imu_params_))
    {
      throw std::logic_error("VioCore::initialize(): IMU data given without IMU config, or missing with it");
    }
    std::optional<ImuBootstrap> imu_bootstrap;
    if (imu)
    {
      gtsam::PreintegratedImuMeasurements pim = integrateBetween(imu_params_, imu->bias, imu->samples, t0, t1);
      const gtsam::Vector3 v1 = pim.predict(gtsam::NavState(T_wc0, imu->v0), imu->bias).velocity();
      imu_bootstrap = ImuBootstrap{imu->v0, v1, imu->bias, pim};
    }
    ba_.initialize(t0, T_wc0, t1, T_wc1, landmark_guesses, observations, imu_bootstrap);
    last_t_ = t1;

    for (const auto &[keyframe, t] : {std::pair<std::size_t, double>{0, t0}, {1, t1}})
    {
      std::vector<Observation> of_keyframe;
      for (const Observation &obs : observations)
      {
        if (obs.keyframe == keyframe)
        {
          of_keyframe.push_back(obs);
        }
      }
      const SplitObservations split = splitObservations(of_keyframe);
      ba_.addLandmarks(t, manager_.updateTracks(keyframe, ba_.pose(keyframe), split.unknown));
    }
  }

  // Sorts each observation into known (its landmark has an L(j) in the window)
  // or unknown (a track that is not a landmark yet, or no longer one).
  VioCore::SplitObservations VioCore::splitObservations(const std::vector<Observation> &observations) const
  {
    SplitObservations split;

    for (const Observation &obs : observations)
    {
      if (ba_.hasLandmark(obs.landmark))
        split.known.push_back(obs);
      else
        split.unknown.push_back(obs);
    }

    return split;
  }

  // The per-keyframe pipeline: split, add the pose, remove its wrong matches,
  // update the waiting room with the OPTIMIZED pose, add whatever became triangulable.
  KeyframeStats VioCore::addKeyframe(std::size_t keyframe, double t, const gtsam::Pose3 &pose_guess,
                                     const std::vector<Observation> &observations,
                                     const std::vector<ImuSample> &imu_samples)
  {
    KeyframeStats stats;

    // IMU from the previous keyframe, integrated with its current bias estimate (thesis pattern)
    std::optional<ImuStep> imu;
    if (imu_params_)
    {
      if (keyframe == 0 || !ba_.hasPose(keyframe - 1))
      {
        throw std::logic_error("VioCore::addKeyframe(): the previous keyframe is not in the window");
      }
      const gtsam::imuBias::ConstantBias bias = ba_.bias(keyframe - 1);
      gtsam::PreintegratedImuMeasurements pim = integrateBetween(imu_params_, bias, imu_samples, last_t_, t);
      const gtsam::NavState previous(ba_.pose(keyframe - 1), ba_.velocity(keyframe - 1));
      imu = ImuStep{pim.predict(previous, bias).velocity(), pim};
    }

    SplitObservations split = splitObservations(observations);
    stats.observations_used = ba_.addPose(keyframe, t, pose_guess, split.known, imu);
    last_t_ = t; // only reached if addPose did not throw

    stats.outliers_removed = ba_.removeOutliersOf(keyframe).size();

    std::vector<NewLandmark> landmarks = manager_.updateTracks(keyframe, ba_.pose(keyframe), split.unknown);

    stats.landmarks_created = ba_.addLandmarks(t, landmarks);

    return stats;
  }

} // namespace gtsam_vio
