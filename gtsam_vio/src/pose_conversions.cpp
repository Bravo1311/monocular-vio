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

  // return the pose for camera to world transform
  gtsam::Pose3 toGtsamPose(const WorldToCamera & pose)
  {
    checkPose(pose);
    Eigen::Matrix4d T_wc = Eigen::Matrix4d::Identity();
    T_wc.block<3, 3>(0, 0) = pose.R.transpose();
    T_wc.block<3, 1>(0, 3) = -pose.R.transpose() * pose.t;    
    return gtsam::Pose3(T_wc);
  }

  // return the pose for world to camera transform
  WorldToCamera fromGtsamPose(const gtsam::Pose3 & T_wc)
  {
    const Eigen::Matrix4d M = T_wc.matrix();
    const Eigen::Matrix3d R_wc = M.block<3, 3>(0, 0);
    const Eigen::Vector3d p_wc = M.block<3, 1>(0, 3);
    return {R_wc.transpose(), -R_wc.transpose() * p_wc};
  }

} // namespace gtsam_vio
