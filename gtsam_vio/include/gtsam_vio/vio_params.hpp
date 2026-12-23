/**
 * @file vio_params.hpp
 * @brief Compile-time constants of the VIO core.
 */
#pragma once

#include <cstddef>

namespace gtsam_vio
{

  /**
   * @brief Compile-time tuning constants.
   *
   * Members are `static constexpr`; passing them by reference (e.g. to
   * std::max) requires C++17, where they are implicitly inline.
   */
  struct VioConstants
  {
    /// @name Input validation
    /// @{
    static constexpr double kRotationOrthogonalityTol = 1e-6; ///< Max |R^T R - I| entry accepted as a rotation.
    /// @}

    /// @name Noise models
    /// @{
    static constexpr double kPixelSigma = 1.0;        ///< Std of a tracked feature position [px].
    static constexpr double kAnchorPriorSigma = 1e-6; ///< Std of the prior fixing the first pose [rad and map units].
    /// Std of the range factor fixing the bootstrap baseline length (the map's scale) [map units].
    /// Not 1e-6: ISAM2 leaves sub-threshold corrections unapplied, and a 0.2 mm
    /// leftover divided by 1e-6 would dominate the graph error (lesson 7.3).
    static constexpr double kScaleAnchorSigma = 1e-3;
    /// @}

    /// @name Outliers (lesson 7.5)
    /// @{
    /// Huber threshold [in standard deviations]: residuals beyond kHuberK * sigma
    /// get linear instead of quadratic cost. 1.345 = 95 % efficiency on Gaussian
    /// noise; the same constant as the thesis (FusionConstants::kHuberK).
    static constexpr double kHuberK = 1.345;
    /// A projection whose pixel error exceeds this is an outlier [px]:
    /// sqrt(5.991) * kPixelSigma, the chi-square 95 % bound for 2 DOF (ORB-SLAM's test).
    static constexpr double kOutlierThresholdPx = 2.448;
    /// Gate for the NEWEST keyframe's projection factors, right after it is added [px].
    /// Wider than kOutlierThresholdPx because only one solver step has run: an
    /// unsettled pose adds a few px to good measurements, while wrong matches are
    /// tens of px off (docs/concepts.md §20).
    static constexpr double kGatePx = 10.0;
    /// @}

    /// @name Landmark creation (lesson 8.1)
    /// @{
    /// Minimum angle between two viewing rays of a track before it is triangulated [deg].
    /// Depth error grows like (pixel noise) / angle: at 1.5 deg and 1 px (f = 458),
    /// depth is known to ~8 %. ORB-SLAM uses ~1.15 deg (cos parallax < 0.9998).
    static constexpr double kMinTriangulationAngleDeg = 1.5;
    /// @}

    /// @name ISAM2 / fixed-lag smoother
    /// @{
    /// Fixed-lag window [s]: variables last touched longer ago are marginalized.
    /// 2 s at ~5 keyframes/s keeps ~10 keyframes (VINS-Mono's window is 10).
    static constexpr double kSmootherLagSec = 4.0;

    // IMU (lesson 9)
    static constexpr double kGravity = 9.81;                  ///< Magnitude of gravity [m/s^2]; navigation frame is z-up.
    static constexpr double kImuIntegrationSigma = 1e-4;      ///< Std of the preintegration's own integration error (continuous time).
    static constexpr double kVelocityPriorSigma = 0.05;       ///< Std of the prior on V(0) [m/s] (oracle velocity until lesson 10).
    static constexpr double kAccelBiasPriorSigma = 0.1;       ///< Std of the prior on B(0)'s accelerometer part [m/s^2].
    static constexpr double kGyroBiasPriorSigma = 0.01;       ///< Std of the prior on B(0)'s gyroscope part [rad/s].
    static constexpr double kRelinearizeThreshold = 0.01; ///< Relinearize a variable once its update exceeds this.
    static constexpr int kRelinearizeSkip = 1;            ///< Check for relinearization every N updates.
    static constexpr std::size_t kMinKeyframeObservations = 6; ///< A pose needs >= 3 points (2 equations each) for 6 DOF; use some margin.
    /// @}
  };

} // namespace gtsam_vio
