/**
 * @file test_imu_preintegration.cpp
 * @brief Lesson 9.2: preintegration parameters and the zero-order-hold integration.
 *
 * Synthetic IMU signals with known answers: at rest, constant turning, interval
 * edges, and an IMU mounted turned relative to the camera (body_P_sensor).
 */
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "gtsam_vio/imu_preintegration.hpp"
#include "gtsam_vio/vio_params.hpp"

using namespace gtsam_vio;

namespace
{

  const ImuNoiseParams kEuroc{1.6968e-04, 1.9393e-05, 2.0e-3, 3.0e-3}; // MH_01 imu0/sensor.yaml

  /// Samples every 5 ms from t_begin to t_end with constant gyro and accel.
  std::vector<ImuSample> constantSamples(double t_begin, double t_end, const Eigen::Vector3d & gyro,
                                         const Eigen::Vector3d & accel)
  {
    std::vector<ImuSample> samples;
    for (int i = 0; t_begin + 0.005 * i < t_end - 1e-12; ++i)
    {
      samples.push_back({t_begin + 0.005 * i, gyro, accel});
    }
    return samples;
  }

  const Eigen::Vector3d kAtRest(0.0, 0.0, VioConstants::kGravity); // z-up IMU, gravity reaction

} // namespace

TEST(ImuPreintegration, ParamsUseTheNoiseDensitiesAndTheImuPose)
{
  const gtsam::Pose3 camera_P_imu(gtsam::Rot3::Rx(0.3), gtsam::Point3(0.02, -0.06, 0.01));
  const auto params = makePreintegrationParams(kEuroc, camera_P_imu);

  EXPECT_NEAR(params->n_gravity.z(), -VioConstants::kGravity, 1e-12);
  EXPECT_NEAR(params->gyroscopeCovariance(0, 0), 1.6968e-04 * 1.6968e-04, 1e-18);
  EXPECT_NEAR(params->accelerometerCovariance(2, 2), 2.0e-3 * 2.0e-3, 1e-15);
  EXPECT_NEAR(params->gyroscopeCovariance(0, 1), 0.0, 1e-18);
  EXPECT_NEAR(params->integrationCovariance(1, 1), VioConstants::kImuIntegrationSigma * VioConstants::kImuIntegrationSigma, 1e-18);
  ASSERT_TRUE(params->body_P_sensor.has_value());
  EXPECT_TRUE(params->body_P_sensor->equals(camera_P_imu, 1e-12));
}

TEST(ImuPreintegration, AtRestThePredictionStaysPut)
{
  const auto params = makePreintegrationParams(kEuroc, gtsam::Pose3());
  const auto samples = constantSamples(0.0, 0.5, Eigen::Vector3d::Zero(), kAtRest);
  const auto pim = integrateBetween(params, gtsam::imuBias::ConstantBias(), samples, 0.0, 0.5);

  EXPECT_NEAR(pim.deltaTij(), 0.5, 1e-12);
  const gtsam::NavState start(gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 2, 3)), gtsam::Vector3::Zero());
  const gtsam::NavState end = pim.predict(start, gtsam::imuBias::ConstantBias());
  EXPECT_LT((end.position() - gtsam::Point3(1, 2, 3)).norm(), 1e-9);
  EXPECT_LT(end.velocity().norm(), 1e-9);
}

TEST(ImuPreintegration, ConstantTurningGivesTheRotationAngle)
{
  const auto params = makePreintegrationParams(kEuroc, gtsam::Pose3());
  const auto samples = constantSamples(0.0, 0.5, Eigen::Vector3d(0, 0, 0.3), kAtRest);
  const auto pim = integrateBetween(params, gtsam::imuBias::ConstantBias(), samples, 0.0, 0.5);
  EXPECT_TRUE(pim.deltaRij().equals(gtsam::Rot3::Rz(0.15), 1e-9)); // 0.3 rad/s for 0.5 s
}

TEST(ImuPreintegration, IntegratesExactlyFromT0ToT1)
{
  // Samples at 0, 5, 10, 15 ms; [7, 18] ms uses sample 5 for 3 ms, 10 for 5 ms, 15 for 3 ms.
  std::vector<ImuSample> samples;
  for (int i = 0; i < 4; ++i)
  {
    samples.push_back({0.005 * i, Eigen::Vector3d(0, 0, 0.1 * i), kAtRest});
  }
  const auto params = makePreintegrationParams(kEuroc, gtsam::Pose3());
  const auto pim = integrateBetween(params, gtsam::imuBias::ConstantBias(), samples, 0.007, 0.018);

  EXPECT_NEAR(pim.deltaTij(), 0.011, 1e-12);
  const double angle = 0.1 * 0.003 + 0.2 * 0.005 + 0.3 * 0.003;
  EXPECT_TRUE(pim.deltaRij().equals(gtsam::Rot3::Rz(angle), 1e-9)) << "expected " << angle;
}

TEST(ImuPreintegration, ATurnedImuIsTurnedIntoTheCameraFrame)
{
  // The IMU turns about ITS z; mounted 90 deg about x relative to the camera,
  // the camera turns about the camera's -y (Rx(90) maps the IMU's z onto -y).
  const gtsam::Pose3 camera_P_imu(gtsam::Rot3::Rx(M_PI / 2), gtsam::Point3());
  const auto params = makePreintegrationParams(kEuroc, camera_P_imu);
  const Eigen::Vector3d accel_imu = camera_P_imu.rotation().inverse() * Eigen::Vector3d(0, 0, VioConstants::kGravity);
  const auto samples = constantSamples(0.0, 0.5, Eigen::Vector3d(0, 0, 0.3), accel_imu);
  const auto pim = integrateBetween(params, gtsam::imuBias::ConstantBias(), samples, 0.0, 0.5);
  EXPECT_TRUE(pim.deltaRij().equals(gtsam::Rot3::Ry(-0.15), 1e-9)) << pim.deltaRij();
}

TEST(ImuPreintegration, RejectsBadIntervalsAndSamples)
{
  const auto params = makePreintegrationParams(kEuroc, gtsam::Pose3());
  const gtsam::imuBias::ConstantBias bias;
  const auto samples = constantSamples(0.0, 0.1, Eigen::Vector3d::Zero(), kAtRest);
  EXPECT_THROW(integrateBetween(params, bias, samples, 0.05, 0.05), std::invalid_argument);  // empty interval
  EXPECT_THROW(integrateBetween(params, bias, {}, 0.0, 0.05), std::invalid_argument);         // no samples
  EXPECT_THROW(integrateBetween(params, bias, samples, -0.01, 0.05), std::invalid_argument);  // first sample after t0
  std::vector<ImuSample> shuffled = samples;
  std::swap(shuffled[2], shuffled[3]);
  EXPECT_THROW(integrateBetween(params, bias, shuffled, 0.0, 0.05), std::invalid_argument);   // not increasing
}
