#include "gtsam_vio/pose_conversions.hpp"

#include <stdexcept>

#include "gtsam_vio/vio_params.hpp"

namespace gtsam_vio
{

  namespace
  {

    /// Throws std::invalid_argument unless (R, t) is finite and R is a proper rotation.
    void checkPose(const WorldToCamera & pose)
    {
      if (!pose.R.allFinite() || !pose.t.allFinite())
      {
        throw std::invalid_argument("Pose must be finite");
      }
      const double orthogonality =
        (pose.R.transpose() * pose.R - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
      if (orthogonality > VioConstants::kRotationOrthogonalityTol || pose.R.determinant() <= 0.0)
      {
        throw std::invalid_argument("R is not a proper rotation matrix");
      }
    }

  } // namespace

  gtsam::Pose3 toGtsamPose(const WorldToCamera & pose)
  {
    checkPose(pose);

    // YOUR IMPLEMENTATION
    // Goal: return the camera -> world pose T_wc as a gtsam::Pose3.
    //   pose.R, pose.t describe   X_camera = R * X_world + t.
    //   Solve that equation for X_world to find R_WC and p_WC.
    // Useful GTSAM pieces:
    //   gtsam::Rot3(const Eigen::Matrix3d &)       a rotation from a matrix
    //   gtsam::Point3 is an Eigen::Vector3d
    //   gtsam::Pose3(const Rot3 &, const Point3 &) rotation + translation
    //   pose3.inverse()                            the opposite direction
    // Two equally good ways: build R_WC and p_WC yourself, or build the
    // world -> camera Pose3 and invert it. Try the first one first.
    return gtsam::Pose3(); // placeholder: identity, so the tests fail
  }

  WorldToCamera fromGtsamPose(const gtsam::Pose3 & T_wc)
  {
    // YOUR IMPLEMENTATION
    // Goal: the inverse of toGtsamPose(). Return {R, t} with
    //   X_camera = R * X_world + t.
    // Useful: T_wc.rotation().matrix() (Eigen::Matrix3d), T_wc.translation()
    // (Point3), T_wc.inverse().
    (void)T_wc;
    return {Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero()}; // placeholder
  }

} // namespace gtsam_vio
