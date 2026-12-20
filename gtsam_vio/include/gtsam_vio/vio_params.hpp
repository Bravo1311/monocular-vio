/**
 * @file vio_params.hpp
 * @brief Compile-time constants of the VIO core.
 */
#pragma once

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
  };

} // namespace gtsam_vio
