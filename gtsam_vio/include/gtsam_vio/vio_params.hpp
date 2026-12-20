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

    /// @name ISAM2 / fixed-lag smoother
    /// @{
    /// Fixed-lag window [s]: variables last touched longer ago are marginalized.
    /// 2 s at ~5 keyframes/s keeps ~10 keyframes (VINS-Mono's window is 10).
    static constexpr double kSmootherLagSec = 4.0;
    static constexpr double kRelinearizeThreshold = 0.01; ///< Relinearize a variable once its update exceeds this.
    static constexpr int kRelinearizeSkip = 1;            ///< Check for relinearization every N updates.
    static constexpr std::size_t kMinKeyframeObservations = 6; ///< A pose needs >= 3 points (2 equations each) for 6 DOF; use some margin.
    /// @}
  };

} // namespace gtsam_vio
