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
    static constexpr double kAnchorPriorSigma = 1e-6; ///< Std of the gauge-fixing pose priors [rad and map units].
    /// @}

    /// @name ISAM2
    /// @{
    static constexpr double kRelinearizeThreshold = 0.01; ///< Relinearize a variable once its update exceeds this.
    static constexpr int kRelinearizeSkip = 1;            ///< Check for relinearization every N updates.
    static constexpr std::size_t kMinKeyframeObservations = 6; ///< A pose needs >= 3 points (2 equations each) for 6 DOF; use some margin.
    /// @}
  };

} // namespace gtsam_vio
