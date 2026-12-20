/**
 * @file pose_conversions.hpp
 * @brief Conversions between the frontend pose convention and GTSAM's Pose3.
 *
 * The frontend stores world -> camera poses (OpenCV). A GTSAM Pose3 for a
 * camera means camera -> world: its rotation is the camera orientation in the
 * world and its translation is the camera position. Every pose crossing the
 * Python/C++ boundary goes through these two functions
 * (docs/concepts.md, section 3).
 */
#pragma once

#include <gtsam/geometry/Pose3.h>

#include "gtsam_vio/types.hpp"

namespace gtsam_vio
{

  /**
   * @brief Converts a frontend pose (world -> camera) into a GTSAM Pose3 (camera -> world).
   *
   * The result T_wc satisfies X_world = R_WC * X_camera + p_WC.
   *
   * @param pose World -> camera pose with X_camera = R * X_world + t.
   * @return Camera -> world pose T_wc.
   * @throws std::invalid_argument If R or t is not finite, or R is not a proper
   *         rotation (|R^T R - I| <= VioConstants::kRotationOrthogonalityTol and det(R) = +1).
   */
  gtsam::Pose3 toGtsamPose(const WorldToCamera & pose);

  /**
   * @brief Converts a GTSAM Pose3 (camera -> world) into a frontend pose (world -> camera).
   *
   * Exactly undoes toGtsamPose().
   *
   * @param T_wc Camera -> world pose.
   * @return World -> camera pose {R, t} with X_camera = R * X_world + t.
   */
  WorldToCamera fromGtsamPose(const gtsam::Pose3 & T_wc);

} // namespace gtsam_vio
