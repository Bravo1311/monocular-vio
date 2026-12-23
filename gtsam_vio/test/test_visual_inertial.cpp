/**
 * @file test_visual_inertial.cpp
 * @brief Lesson 9.3: IMU factors in the fixed-lag smoother, on a synthetic flight
 *        whose camera poses, velocities, landmarks and IMU readings are all known.
 *
 * World: z up, metres (what the IMU needs). The camera looks along world +x and
 * sways sideways along y (0.5 m amplitude) while slowly turning about z, so the
 * accelerometer sees real accelerations and the gyroscope a real rotation rate.
 * The IMU sits at the camera (body_P_sensor = identity); lesson 9.2's tests cover
 * a turned IMU. IMU readings are exact at 1 kHz.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/PinholeCamera.h>

#include "gtsam_vio/incremental_bundle_adjustment.hpp"
#include "gtsam_vio/vio_core.hpp"

using namespace gtsam_vio;

namespace
{

  const ImuNoiseParams kEuroc{1.6968e-04, 1.9393e-05, 2.0e-3, 3.0e-3};
  constexpr double kAmplitude = 0.5;  // sideways sway [m]
  constexpr double kOmega = 1.5;      // sway frequency [rad/s]
  constexpr double kYawRate = 0.1;    // slow turn [rad/s]
  constexpr double kKeyframeDt = 0.25;

  /// Camera axes (x right, y down, z forward) when looking along world +x.
  gtsam::Rot3 lookingAlongX() { return gtsam::Rot3(gtsam::Matrix3((gtsam::Matrix3() << 0, 0, 1, -1, 0, 0, 0, -1, 0).finished())); }

  gtsam::Rot3 rotation(double t) { return gtsam::Rot3::Rz(kYawRate * t) * lookingAlongX(); }
  gtsam::Point3 position(double t) { return {0.0, kAmplitude * std::sin(kOmega * t), 1.5}; }
  gtsam::Vector3 velocity(double t) { return {0.0, kAmplitude * kOmega * std::cos(kOmega * t), 0.0}; }
  gtsam::Vector3 acceleration(double t) { return {0.0, -kAmplitude * kOmega * kOmega * std::sin(kOmega * t), 0.0}; }
  gtsam::Pose3 pose(double t) { return {rotation(t), position(t)}; }

  /// Exact IMU readings in the camera frame, 1 kHz, from t_begin to t_end.
  std::vector<ImuSample> imuSamples(double t_begin, double t_end)
  {
    std::vector<ImuSample> samples;
    for (int i = 0; t_begin + 0.001 * i < t_end + 1e-9; ++i)
    {
      const double t = t_begin + 0.001 * i;
      const double tm = t + 0.0005; // midpoint of the sample's hold interval: second-order exact
      const gtsam::Matrix3 R_wc = rotation(tm).matrix();
      const gtsam::Vector3 gyro = R_wc.transpose() * gtsam::Vector3(0, 0, kYawRate);
      const gtsam::Vector3 accel = R_wc.transpose() * (acceleration(tm) + gtsam::Vector3(0, 0, VioConstants::kGravity));
      samples.push_back({t, gyro, accel});
    }
    return samples;
  }

  struct Flight
  {
    gtsam::Cal3_S2::shared_ptr K = std::make_shared<gtsam::Cal3_S2>(458.0, 458.0, 0.0, 376.0, 240.0);
    std::vector<double> times;
    std::vector<gtsam::Point3> landmarks;
    std::vector<std::vector<Observation>> observations; ///< Per keyframe, exact pixels.
  };

  Flight makeFlight(std::size_t keyframes)
  {
    Flight flight;
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> ux(5.0, 9.0), uy(-4.0, 4.0), uz(-0.5, 3.5);
    for (int j = 0; j < 150; ++j)
    {
      flight.landmarks.emplace_back(ux(rng), uy(rng), uz(rng));
    }
    for (std::size_t k = 0; k < keyframes; ++k)
    {
      flight.times.push_back(kKeyframeDt * static_cast<double>(k));
      const gtsam::PinholeCamera<gtsam::Cal3_S2> camera(pose(flight.times.back()), *flight.K);
      std::vector<Observation> seen;
      for (std::size_t j = 0; j < flight.landmarks.size(); ++j)
      {
        const gtsam::Point3 p = pose(flight.times.back()).transformTo(flight.landmarks[j]);
        if (p.z() < 0.5)
          continue;
        const gtsam::Point2 uv = camera.project(flight.landmarks[j]);
        if (uv.x() < 0 || uv.x() > 752 || uv.y() < 0 || uv.y() > 480)
          continue;
        seen.push_back({k, j, uv});
      }
      flight.observations.push_back(seen);
    }
    return flight;
  }

  /// Bootstrap landmarks: seen by BOTH keyframes 0 and 1 (one view does not fix a point).
  std::map<std::size_t, gtsam::Point3> bootstrapGuesses(const Flight & flight)
  {
    std::map<std::size_t, int> views;
    for (std::size_t k = 0; k < 2; ++k)
      for (const Observation & obs : flight.observations[k])
        ++views[obs.landmark];
    std::map<std::size_t, gtsam::Point3> guesses;
    for (const auto & [j, n] : views)
      if (n == 2)
        guesses[j] = flight.landmarks[j];
    return guesses;
  }

  gtsam::Pose3 nudged(const gtsam::Pose3 & p, double rad, double m)
  {
    return p.compose(gtsam::Pose3(gtsam::Rot3::RzRyRx(rad, -rad, rad), gtsam::Point3(m, -m, m)));
  }

  /// Visual-inertial bundle adjustment on the flight: true bootstrap, nudged later guesses.
  IncrementalBundleAdjustment runFlight(const Flight & flight, double lag_s, double nudge_rad, double nudge_m)
  {
    IncrementalBundleAdjustment ba(flight.K, lag_s, kEuroc);
    const auto params = makePreintegrationParams(kEuroc, gtsam::Pose3());
    const gtsam::imuBias::ConstantBias zero;

    const std::map<std::size_t, gtsam::Point3> guesses = bootstrapGuesses(flight);
    std::vector<Observation> first_two = flight.observations[0];
    first_two.insert(first_two.end(), flight.observations[1].begin(), flight.observations[1].end());
    const double t0 = flight.times[0], t1 = flight.times[1];
    ba.initialize(t0, pose(t0), t1, pose(t1), guesses, first_two,
                  ImuBootstrap{velocity(t0), velocity(t1), zero, integrateBetween(params, zero, imuSamples(t0, t1), t0, t1)});

    for (std::size_t k = 2; k < flight.times.size(); ++k)
    {
      const double ta = flight.times[k - 1], tb = flight.times[k];
      const auto pim = integrateBetween(params, ba.bias(k - 1), imuSamples(ta, tb), ta, tb);
      ba.addPose(k, tb, nudged(pose(tb), nudge_rad, nudge_m), flight.observations[k],
                 ImuStep{velocity(tb) + gtsam::Vector3(0.1, -0.1, 0.05), pim});
    }
    return ba;
  }

} // namespace

TEST(VisualInertial, ImuFactorsAgreeWithTheTruth)
{
  // Exact poses and velocities as guesses: if the IMU readings, the frames and the
  // factor wiring are right, the graph has (almost) no error and nothing moves.
  const Flight flight = makeFlight(8);
  const IncrementalBundleAdjustment ba = runFlight(flight, 10.0, 0.0, 0.0);
  for (std::size_t k = 0; k < 8; ++k)
  {
    EXPECT_LT((ba.pose(k).translation() - position(flight.times[k])).norm(), 1e-3) << "keyframe " << k;
    EXPECT_LT((ba.velocity(k) - velocity(flight.times[k])).norm(), 0.02) << "keyframe " << k;
  }
}

TEST(VisualInertial, RecoversPosesAndVelocitiesFromRoughGuesses)
{
  const Flight flight = makeFlight(12);
  IncrementalBundleAdjustment ba = runFlight(flight, 10.0, 0.02, 0.05); // ~1 deg, 5 cm off; velocity 15 cm/s off
  ba.refine(3);
  for (std::size_t k = 0; k < 12; ++k)
  {
    EXPECT_LT((ba.pose(k).translation() - position(flight.times[k])).norm(), 0.01) << "keyframe " << k;
    EXPECT_LT((ba.velocity(k) - velocity(flight.times[k])).norm(), 0.03) << "keyframe " << k;
  }
  EXPECT_LT(ba.bias(11).vector().norm(), 0.05); // true bias is zero
}

TEST(VisualInertial, VelocityAndBiasLeaveTheWindowWithTheirPose)
{
  const Flight flight = makeFlight(12);
  const IncrementalBundleAdjustment ba = runFlight(flight, 1.0, 0.0, 0.0); // 1 s window, keyframes 0.25 s apart
  EXPECT_FALSE(ba.hasPose(0));
  EXPECT_THROW(ba.velocity(0), std::exception);
  EXPECT_THROW(ba.bias(0), std::exception);
  EXPECT_NO_THROW(ba.velocity(11));
  EXPECT_NO_THROW(ba.bias(11));
}

TEST(VisualInertial, ImuDataMustMatchTheMode)
{
  const Flight flight = makeFlight(3);
  const std::map<std::size_t, gtsam::Point3> guesses = bootstrapGuesses(flight);

  IncrementalBundleAdjustment with_imu(flight.K, 4.0, kEuroc);
  EXPECT_THROW(with_imu.initialize(0.0, pose(0.0), 0.25, pose(0.25), guesses, flight.observations[0]),
               std::logic_error); // visual-inertial, but no IMU part
}

TEST(VisualInertial, VioCoreIntegratesTheImuBetweenKeyframes)
{
  // The full per-keyframe pipeline with IMU samples, as the Python bridge will call it.
  const Flight flight = makeFlight(10);
  VioCore core(flight.K, 10.0, ImuConfig{kEuroc, gtsam::Pose3()});
  const std::map<std::size_t, gtsam::Point3> guesses = bootstrapGuesses(flight);
  std::vector<Observation> first_two = flight.observations[0];
  first_two.insert(first_two.end(), flight.observations[1].begin(), flight.observations[1].end());
  core.initialize(0.0, pose(0.0), 0.25, pose(0.25), guesses, first_two,
                  ImuStart{imuSamples(0.0, 0.25), velocity(0.0), gtsam::imuBias::ConstantBias()});

  for (std::size_t k = 2; k < 10; ++k)
  {
    const double ta = flight.times[k - 1], tb = flight.times[k];
    core.addKeyframe(k, tb, nudged(pose(tb), 0.01, 0.03), flight.observations[k], imuSamples(ta, tb));
  }
  EXPECT_THROW(core.addKeyframe(10, 2.5, pose(2.5), flight.observations[9]), std::invalid_argument); // no samples
  for (std::size_t k = 0; k < 10; ++k)
  {
    EXPECT_LT((core.backend().pose(k).translation() - position(flight.times[k])).norm(), 0.01) << "keyframe " << k;
    EXPECT_LT((core.backend().velocity(k) - velocity(flight.times[k])).norm(), 0.03) << "keyframe " << k;
  }
}
