/**
 * @file imu_preintegration.hpp
 * @brief IMU preintegration between keyframes (lesson 9.2), thesis fusion_core pattern.
 *
 * X(k) are CAMERA poses (camera -> world). The IMU sits elsewhere on the drone,
 * so the preintegration is told the IMU's pose in the camera frame
 * (PreintegrationParams::body_P_sensor; GTSAM's "body" is our camera). On EuRoC
 * that is the inverse of cam0's T_BS, because EuRoC's body frame is the IMU frame.
 *
 * The navigation (world) frame must be z-up and metric (MakeSharedU): until
 * lesson 10 the VO world is rotated and scaled with ground truth ("oracle init").
 */
#pragma once

#include <memory>
#include <vector>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/navigation/ImuFactor.h>

namespace gtsam_vio
{

  /// One IMU sample in the IMU frame.
  struct ImuSample
  {
    double t;              ///< Time [s], same clock as the keyframes.
    Eigen::Vector3d gyro;  ///< Angular velocity [rad/s].
    Eigen::Vector3d accel; ///< Specific force [m/s^2] (+9.81 along "up" at rest).
  };

  /// Continuous-time IMU noise, as in a Kalibr / EuRoC imu0/sensor.yaml.
  struct ImuNoiseParams
  {
    double gyro_noise_density;  ///< [rad/s/sqrt(Hz)]
    double gyro_random_walk;    ///< [rad/s^2/sqrt(Hz)]
    double accel_noise_density; ///< [m/s^2/sqrt(Hz)]
    double accel_random_walk;   ///< [m/s^3/sqrt(Hz)]
  };

  /// IMU part of the bootstrap (lesson 9.3): what IncrementalBundleAdjustment::initialize needs.
  struct ImuBootstrap
  {
    gtsam::Vector3 v0;                         ///< V(0), world frame [m/s]; also its prior mean.
    gtsam::Vector3 v1;                         ///< Initial value of V(1).
    gtsam::imuBias::ConstantBias bias;         ///< Prior mean of B(0), initial value of B(0) and B(1).
    gtsam::PreintegratedImuMeasurements pim01; ///< The IMU from keyframe 0 to keyframe 1.
  };

  /// IMU part of one keyframe (lesson 9.3): what IncrementalBundleAdjustment::addPose needs.
  struct ImuStep
  {
    gtsam::Vector3 velocity_guess;           ///< Initial value of V(k).
    gtsam::PreintegratedImuMeasurements pim; ///< The IMU from keyframe k-1 to k, integrated with B(k-1)'s estimate.
  };

  /**
   * @brief Preintegration parameters: z-up navigation frame with gravity
   *        VioConstants::kGravity, the noise densities as continuous-time
   *        covariances, integration error kImuIntegrationSigma, and the IMU's
   *        pose in the camera frame as body_P_sensor.
   */
  std::shared_ptr<gtsam::PreintegrationParams> makePreintegrationParams(const ImuNoiseParams & noise,
                                                                        const gtsam::Pose3 & camera_P_imu);

  /**
   * @brief Integrates the IMU from t0 to t1 with the given bias estimate.
   *
   * Zero-order hold: sample i holds from max(t_i, t0) until min(t_{i+1}, t1)
   * (the last sample until t1), the same selection as Python's imu_between().
   *
   * @throws std::invalid_argument If t1 <= t0, samples is empty or not
   *         increasing in time, or the samples do not cover t0 (first sample after t0).
   */
  gtsam::PreintegratedImuMeasurements integrateBetween(const std::shared_ptr<gtsam::PreintegrationParams> & params,
                                                       const gtsam::imuBias::ConstantBias & bias,
                                                       const std::vector<ImuSample> & samples, double t0, double t1);

} // namespace gtsam_vio
