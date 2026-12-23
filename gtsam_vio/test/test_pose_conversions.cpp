/**
 * @file test_pose_conversions.cpp
 * @brief Convention tests for frontend pose (world -> camera) <-> GTSAM Pose3 (camera -> world).
 *
 * @details
 * Uses the example of docs/concepts.md, sections 2-4: a camera at world
 * position (2, 0, 0) with a 10 degree heading. Camera axes: x right, y down,
 * z forward.
 *
 * @par Pass criteria
 * - The Pose3 translation is the camera position, not the frontend's t.
 * - The Pose3 rotation is the camera orientation in the world.
 * - GTSAM projects a world point to the same pixel as K * (R X + t).
 * - fromGtsamPose(toGtsamPose(p)) == p.
 * - Non-rotation matrices are rejected.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/PinholeCamera.h>

#include "gtsam_vio/pose_conversions.hpp"

using gtsam_vio::WorldToCamera;
using gtsam_vio::fromGtsamPose;
using gtsam_vio::toGtsamPose;

namespace
{

  /// Rotation by `degrees` about the camera's vertical axis (y points down).
  Eigen::Matrix3d yaw(double degrees)
  {
    const double a = degrees * M_PI / 180.0;
    Eigen::Matrix3d R;
    R << std::cos(a), 0, std::sin(a),
         0,           1, 0,
        -std::sin(a), 0, std::cos(a);
    return R;
  }

  /// Frontend pose of a camera standing at `center` with heading `degrees`.
  WorldToCamera frontendPose(const Eigen::Vector3d & center, double degrees)
  {
    const Eigen::Matrix3d R_cw = yaw(degrees).transpose();
    return {R_cw, -R_cw * center};
  }

} // namespace

// The trap from docs/concepts.md section 3: the GTSAM translation must be the
// camera POSITION (2, 0, 0), not the frontend's t = (-1.97, 0, -0.35).
TEST(PoseConversions, GtsamTranslationIsTheCameraPosition)
{
  const WorldToCamera pose = frontendPose({2, 0, 0}, 10);
  ASSERT_NEAR(pose.t.x(), -1.97, 0.01); // the frontend t really is something else

  const gtsam::Pose3 T_wc = toGtsamPose(pose);
  EXPECT_TRUE(T_wc.translation().isApprox(Eigen::Vector3d(2, 0, 0), 1e-12))
    << "got " << T_wc.translation().transpose();
}

// The camera's z axis (viewing direction) in the world is the third column of
// R_WC: a 10 degree heading in the world x-z plane.
TEST(PoseConversions, GtsamRotationIsTheCameraOrientation)
{
  const gtsam::Pose3 T_wc = toGtsamPose(frontendPose({2, 0, 0}, 10));
  const Eigen::Vector3d forward = T_wc.rotation().matrix().col(2);
  const double a = 10 * M_PI / 180.0;
  EXPECT_TRUE(forward.isApprox(Eigen::Vector3d(std::sin(a), 0, std::cos(a)), 1e-12))
    << "got " << forward.transpose();
}

// What matters in practice: GTSAM projects a world point to the same pixel as
// the frontend formula K * (R X + t). Every projection factor relies on this.
TEST(PoseConversions, GtsamProjectsToTheSamePixelAsTheFrontend)
{
  const WorldToCamera pose = frontendPose({2, 0.3, -0.5}, 25);
  const gtsam::Cal3_S2 K(458.0, 458.0, 0.0, 376.0, 240.0);
  const Eigen::Vector3d X_w(3.0, 0.5, 5.0);

  const Eigen::Vector3d X_c = pose.R * X_w + pose.t;
  const Eigen::Vector3d h = K.K() * X_c;
  const Eigen::Vector2d expected = h.head<2>() / h.z();

  const gtsam::PinholeCamera<gtsam::Cal3_S2> camera(toGtsamPose(pose), K);
  const gtsam::Point2 actual = camera.project(X_w);
  EXPECT_NEAR(actual.x(), expected.x(), 1e-9);
  EXPECT_NEAR(actual.y(), expected.y(), 1e-9);
}

TEST(PoseConversions, RoundTripRestoresTheFrontendPose)
{
  const WorldToCamera pose = frontendPose({-1.5, 0.2, 4.0}, -37);
  const WorldToCamera back = fromGtsamPose(toGtsamPose(pose));
  EXPECT_TRUE(back.R.isApprox(pose.R, 1e-12));
  EXPECT_TRUE(back.t.isApprox(pose.t, 1e-12));
}

// An unrotated camera at (1, 2, 3) sees the world origin at (-1, -2, -3).
TEST(PoseConversions, FromGtsamGivesWorldToCamera)
{
  const gtsam::Pose3 T_wc(gtsam::Rot3(), gtsam::Point3(1, 2, 3));
  const WorldToCamera pose = fromGtsamPose(T_wc);
  EXPECT_TRUE(pose.t.isApprox(Eigen::Vector3d(-1, -2, -3), 1e-12)) << "got " << pose.t.transpose();
}

TEST(PoseConversions, RejectsMatricesThatAreNotRotations)
{
  WorldToCamera stretched = frontendPose({0, 0, 0}, 0);
  stretched.R(0, 0) = 2.0;
  EXPECT_THROW(toGtsamPose(stretched), std::invalid_argument);

  WorldToCamera mirrored = frontendPose({0, 0, 0}, 0);
  mirrored.R(0, 0) = -1.0;
  EXPECT_THROW(toGtsamPose(mirrored), std::invalid_argument);
}

// Lesson 8.5b: round-off in R must not survive into the backend. In the closed
// loop it doubled at every keyframe until checkPose rejected the pose (frame 167).
TEST(PoseConversions, SnapsANearlyExactRotationToAnExactOne)
{
  WorldToCamera pose = frontendPose({2, 0, 1}, 30);
  pose.R(0, 1) += 5e-8; // far above round-off, still accepted (tolerance 1e-6)
  const gtsam::Pose3 T_wc = toGtsamPose(pose);
  const Eigen::Matrix3d R_wc = T_wc.rotation().matrix();
  EXPECT_LT((R_wc.transpose() * R_wc - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(), 1e-14);
  EXPECT_TRUE(R_wc.isApprox(yaw(30), 1e-7));
  EXPECT_TRUE(T_wc.translation().isApprox(Eigen::Vector3d(2, 0, 1), 1e-6)) << "got " << T_wc.translation().transpose();
}
