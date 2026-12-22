/**
 * @file bindings.cpp
 * @brief Python module `gtsam_vio_py`: VioCore for the Python frontend (lesson 8.4).
 *
 * The ONLY place where the two conventions meet:
 * - Python side: poses world -> camera (R, t), timestamps in integer
 *   nanoseconds, observations as NumPy arrays (ids (N,), pixels (N, 2)).
 * - C++ side: gtsam::Pose3 camera -> world, seconds, std::vector<Observation>.
 * Conversions use pose_conversions.hpp (docs/concepts.md §3), so the C++ ROS
 * node later shares exactly the same code.
 *
 * Keyframe numbers k are the backend's 0, 1, 2, ...; the Python wrapper
 * (monocular_vio/backend.py) maps frame indices to them.
 */
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gtsam_vio/pose_conversions.hpp"
#include "gtsam_vio/vio_core.hpp"

namespace py = pybind11;

namespace gtsam_vio
{

  namespace
  {

    /// Track ids as NumPy gives them (int64), one per row.
    using Ids = Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1>;
    /// Pixels (u, v), one row per observation, row-major like a NumPy (N, 2) array.
    using Pixels = Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor>;

    // Integer nanoseconds (frontend) to seconds (backend timestamps).
    double toSeconds(std::int64_t timestamp_ns)
    {
      return static_cast<double>(timestamp_ns) * 1e-9;
    }

    // Frontend pose (world -> camera) to GTSAM (camera -> world).
    gtsam::Pose3 toPose3(const Eigen::Matrix3d &R, const Eigen::Vector3d &t)
    {
      Eigen::Matrix4d T_wc = Eigen::Matrix4d::Identity();
      T_wc.block<3, 3>(0, 0) = R.transpose();
      T_wc.block<3, 1>(0, 3) = -R.transpose() * t;
      return gtsam::Pose3(T_wc);
    }

    // One keyframe's NumPy observations to the backend's Observation list.
    std::vector<Observation> toObservations(std::size_t keyframe, const Ids &ids, const Pixels &pixels)
    {
      std::vector<Observation> observations;

      // 1. One id per pixel row
      if (ids.rows() != pixels.rows())
      {
        throw std::invalid_argument("ids and pixels differ in length");
      }
      // 2. One Observation per row
      for (Eigen::Index i = 0; i < ids.rows(); ++i)
      {
        if (ids(i) < 0)
        {
          throw std::invalid_argument("negative track id");
        }
        observations.push_back({keyframe,                                    // which keyframe saw it
                                static_cast<std::size_t>(ids(i)),            // track id → landmark index
                                gtsam::Point2(pixels(i, 0), pixels(i, 1))}); // (u, v)
      }

      return observations;
    }

    // GTSAM pose (camera -> world) back to the frontend's (R, t) world -> camera.
    py::tuple toWorldToCamera(const gtsam::Pose3 &T_wc)
    {
      const WorldToCamera pose = fromGtsamPose(T_wc);
      return py::make_tuple(pose.R, pose.t);
    }

  } // namespace

  PYBIND11_MODULE(gtsam_vio_py, m)
  {
    m.doc() = "GTSAM monocular VIO backend (VioCore), lesson 8.4";

    py::class_<VioCore>(m, "VioCore")
        // Python: VioCore(fx, fy, cx, cy, lag_s=4.0). Builds the calibration here.
        .def(py::init([](double fx, double fy, double cx, double cy, double lag_s)
                      { return std::make_unique<VioCore>(std::make_shared<gtsam::Cal3_S2>(fx, fy, 0.0, cx, cy), lag_s); }),
             py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"),
             py::arg("lag_s") = VioConstants::kSmootherLagSec)

        // Python: initialize(t0_ns, R0, t0, ids0, pixels0, t1_ns, R1, t1, ids1, pixels1, landmark_ids, landmark_xyz)
        // The bootstrap pair as keyframes 0 and 1, plus the frontend's bootstrap points (world frame).
        .def("initialize", [](VioCore &core, std::int64_t t0_ns, const Eigen::Matrix3d &R0, const Eigen::Vector3d &t0, const Ids &ids0, const Pixels &pixels0, std::int64_t t1_ns, const Eigen::Matrix3d &R1, const Eigen::Vector3d &t1, const Ids &ids1, const Pixels &pixels1, const Ids &landmark_ids, const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> &landmark_xyz)
             {
               if (landmark_ids.rows() != landmark_xyz.rows())
               {
                 throw std::invalid_argument("landmark_ids and landmark_xyz differ in length");
               }
               std::map<std::size_t, gtsam::Point3> guesses;
               for (Eigen::Index i = 0; i < landmark_ids.rows(); ++i)
               {
                 if (landmark_ids(i) < 0)
                 {
                   throw std::invalid_argument("negative landmark id");
                 }
                 guesses[static_cast<std::size_t>(landmark_ids(i))] = gtsam::Point3(landmark_xyz.row(i).transpose());
               }
               std::vector<Observation> observations = toObservations(0, ids0, pixels0);
               const std::vector<Observation> second = toObservations(1, ids1, pixels1);
               observations.insert(observations.end(), second.begin(), second.end());
               core.initialize(toSeconds(t0_ns), toPose3(R0, t0), toSeconds(t1_ns), toPose3(R1, t1), guesses, observations); }, py::arg("t0_ns"), py::arg("R0"), py::arg("t0"), py::arg("ids0"), py::arg("pixels0"), py::arg("t1_ns"), py::arg("R1"), py::arg("t1"), py::arg("ids1"), py::arg("pixels1"), py::arg("landmark_ids"), py::arg("landmark_xyz"))

        // Python: add_keyframe(k, timestamp_ns, R, t, ids, pixels) -> dict of KeyframeStats.
        // Raises RuntimeError (std::runtime_error) if too few known landmarks.
        .def("add_keyframe", [](VioCore &core, std::size_t k, std::int64_t timestamp_ns, const Eigen::Matrix3d &R, const Eigen::Vector3d &t, const Ids &ids, const Pixels &pixels)
             {
               const KeyframeStats stats =
                   core.addKeyframe(k, toSeconds(timestamp_ns), toPose3(R, t), toObservations(k, ids, pixels));
               py::dict result;
               result["observations_used"] = stats.observations_used;
               result["outliers_removed"] = stats.outliers_removed;
               result["landmarks_created"] = stats.landmarks_created;
               return result; }, py::arg("k"), py::arg("timestamp_ns"), py::arg("R"), py::arg("t"), py::arg("ids"), py::arg("pixels"))

        // Read side, in the frontend's conventions.
        .def("pose", [](const VioCore &core, std::size_t k)
             { return toWorldToCamera(core.backend().pose(k)); }, py::arg("k"), "Optimized (R, t), world -> camera. Raises if k is not in the window.")
        .def("landmark", [](const VioCore &core, std::size_t j)
             { return Eigen::Vector3d(core.backend().landmark(j)); }, py::arg("j"), "Optimized landmark position (world). Raises if j is not in the window.")
        .def("has_pose", [](const VioCore &core, std::size_t k)
             { return core.backend().hasPose(k); }, py::arg("k"))
        .def("has_landmark", [](const VioCore &core, std::size_t j)
             { return core.backend().hasLandmark(j); }, py::arg("j"))
        .def("num_poses", [](const VioCore &core)
             { return core.backend().numPoses(); })
        .def("num_landmarks", [](const VioCore &core)
             { return core.backend().numLandmarks(); });
  }

} // namespace gtsam_vio
