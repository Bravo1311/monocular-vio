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

  // Frontend (world -> camera: R, t) to GTSAM (camera -> world): R_wc = R^T, p_wc = -R^T t.
  // Throws if the pose is not finite or R is not a proper rotation.
  // exact nearest rotation, so round-off cannot pile up in the backend (lesson 8.5b).
  gtsam::Pose3 toGtsamPose(const WorldToCamera & pose)
  {
    checkPose(pose);
    const gtsam::Rot3 R_wc = gtsam::Rot3::ClosestTo(pose.R.transpose());
    return gtsam::Pose3(R_wc, gtsam::Point3(-(R_wc.matrix() * pose.t)));
  }

  // GTSAM (camera -> world) back to the frontend's world -> camera: the same formula.
  WorldToCamera fromGtsamPose(const gtsam::Pose3 & T_wc)
  {
    const Eigen::Matrix4d M = T_wc.matrix();
    const Eigen::Matrix3d R_wc = M.block<3, 3>(0, 0);
    const Eigen::Vector3d p_wc = M.block<3, 1>(0, 3);
    return {R_wc.transpose(), -R_wc.transpose() * p_wc};
  }

} // namespace gtsam_vio
