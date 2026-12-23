/**
 * @file types.hpp
 * @brief Plain data types exchanged between the Python frontend and the VIO core.
 */
#pragma once

#include <cstddef>

#include <Eigen/Dense>
#include <gtsam/geometry/Point2.h>
#include <gtsam/inference/Symbol.h>

namespace gtsam_vio
{

  using gtsam::symbol_shorthand::L; ///< Key generator for landmark variables (Point3).
  using gtsam::symbol_shorthand::X; ///< Key generator for keyframe pose variables (Pose3, camera -> world).
  using gtsam::symbol_shorthand::V; ///< Key generator for camera velocities (Vector3, world frame) [m/s] (lesson 9.3).
  using gtsam::symbol_shorthand::B; ///< Key generator for IMU biases (imuBias::ConstantBias) (lesson 9.3).

  /**
   * @brief A camera pose in the frontend's convention (world -> camera, OpenCV).
   *
   * X_camera = R * X_world + t. The vector t is NOT the camera position; the
   * position is C = -R^T * t. Mirrors monocular_vio.vo.Pose
   * (docs/concepts.md, section 3).
   */
  struct WorldToCamera
  {
    Eigen::Matrix3d R; ///< Rotation from world axes to camera axes.
    Eigen::Vector3d t; ///< Translation in camera axes [map units].
  };

  /**
   * @brief One pixel measurement: keyframe `keyframe` saw landmark `landmark` at `pixel`.
   *
   * Becomes one projection factor between X(keyframe) and L(landmark).
   */
  struct Observation
  {
    std::size_t keyframe; ///< Index of the observing keyframe (key X(keyframe)).
    std::size_t landmark; ///< Index of the observed landmark (key L(landmark)).
    gtsam::Point2 pixel;  ///< Undistorted pixel (u, v) [px].
  };

} // namespace gtsam_vio
