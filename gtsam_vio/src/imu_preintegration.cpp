#include "gtsam_vio/imu_preintegration.hpp"

#include <algorithm>
#include <stdexcept>

#include "gtsam_vio/vio_params.hpp"

namespace gtsam_vio
{

  // z-up navigation frame, EuRoC noise as continuous-time covariances, IMU pose in the camera frame.
  std::shared_ptr<gtsam::PreintegrationParams> makePreintegrationParams(const ImuNoiseParams &noise,
                                                                        const gtsam::Pose3 &camera_P_imu)
  {
    // 1. z-up navigation frame: gravity (0, 0, -kGravity)
    auto params = gtsam::PreintegrationParams::MakeSharedU(VioConstants::kGravity);
    // 2. White noise: continuous-time covariances are the densities squared (GTSAM discretizes)
    params->gyroscopeCovariance = noise.gyro_noise_density * noise.gyro_noise_density * gtsam::I_3x3;
    params->accelerometerCovariance = noise.accel_noise_density * noise.accel_noise_density * gtsam::I_3x3;
    // 3. The preintegration's own integration error
    params->integrationCovariance =
        VioConstants::kImuIntegrationSigma * VioConstants::kImuIntegrationSigma * gtsam::I_3x3;
    // 4. Where the IMU sits in the camera frame: X(k) are camera poses
    params->body_P_sensor = camera_P_imu;
    return params;
  }

  // Zero-order hold over [t0, t1]: sample i covers [max(t_i, t0), min(t_{i+1}, t1)).
  gtsam::PreintegratedImuMeasurements integrateBetween(const std::shared_ptr<gtsam::PreintegrationParams> &params,
                                                       const gtsam::imuBias::ConstantBias &bias,
                                                       const std::vector<ImuSample> &samples, double t0, double t1)
  {
    // 1. Checks
    if (!(t1 > t0))
    {
      throw std::invalid_argument("integrateBetween: expected t1 > t0");
    }
    if (samples.empty() || samples.front().t > t0)
    {
      throw std::invalid_argument("integrateBetween: the samples must start at or before t0");
    }

    // 2. Zero-order hold: sample i covers [max(t_i, t0), min(t_{i+1}, t1))
    gtsam::PreintegratedImuMeasurements pim(params, bias);
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
      const bool last = i + 1 == samples.size();
      if (!last && samples[i + 1].t <= samples[i].t)
      {
        throw std::invalid_argument("integrateBetween: sample times must increase");
      }
      const double start = std::max(samples[i].t, t0);
      const double end = std::min(last ? t1 : samples[i + 1].t, t1);
      if (end > start)
      {
        pim.integrateMeasurement(samples[i].accel, samples[i].gyro, end - start);
      }
    }
    return pim;
  }

} // namespace gtsam_vio
