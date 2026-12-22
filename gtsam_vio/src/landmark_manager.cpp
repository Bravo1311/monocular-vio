#include "gtsam_vio/landmark_manager.hpp"

#include <algorithm>
#include <cmath>
#include <set>

#include <gtsam/geometry/PinholeCamera.h>
#include <gtsam/geometry/triangulation.h>

namespace gtsam_vio
{

  // Angle between the world-frame viewing rays of two sightings of a track [rad].
  // Only camera translation creates an angle; pure rotation gives 0.
  double rayAngle(const gtsam::Cal3_S2 &K, const TrackObservation &a, const TrackObservation &b)
  {
    // 1. Pixel -> normalized image coordinates (x, y) = ((u - cx) / fx, (v - cy) / fy)
    const gtsam::Point2 xa = K.calibrate(a.pixel);
    const gtsam::Point2 xb = K.calibrate(b.pixel);

    // 2. Ray direction in the camera frame is (x, y, 1); rotate it into the world frame
    const gtsam::Point3 da = a.T_wc.rotation() * gtsam::Point3(xa.x(), xa.y(), 1.0);
    const gtsam::Point3 db = b.T_wc.rotation() * gtsam::Point3(xb.x(), xb.y(), 1.0);

    // 3. Angle between the two world directions (clamped: rounding can push cos past 1)
    const double cos_angle = std::clamp(da.dot(db) / (da.norm() * db.norm()), -1.0, 1.0);
    return std::acos(cos_angle);
  }

  // 3D point where a track's rays cross (DLT + refinement), or nullopt if there are
  // < 2 views, GTSAM fails, or the point is behind / disagrees with any camera.
  std::optional<gtsam::Point3> triangulateTrack(const gtsam::Cal3_S2::shared_ptr &K,
                                                const std::vector<TrackObservation> &track)
  {
    // 1. One view gives a direction, not a point
    if (track.size() < 2)
    {
      return std::nullopt;
    }

    // 2. Poses and pixels in matching order
    std::vector<gtsam::Pose3> poses;
    gtsam::Point2Vector pixels;
    for (const TrackObservation &observation : track)
    {
      poses.push_back(observation.T_wc);
      pixels.push_back(observation.pixel);
    }

    // 3. Where the rays cross: linear (DLT) solution, then nonlinear refinement
    gtsam::Point3 point;
    try
    {
      point = gtsam::triangulatePoint3<gtsam::Cal3_S2>(poses, K, pixels, 1e-9, true);
    }
    catch (const std::exception &) // underconstrained, behind a camera, or refinement failure
    {
      return std::nullopt;
    }

    // 4. Sanity checks against every view
    for (const TrackObservation &observation : track)
    {
      const gtsam::PinholeCamera<gtsam::Cal3_S2> camera(observation.T_wc, *K);
      // In front of the camera (positive depth in the camera frame)
      if (camera.pose().transformTo(point).z() <= 0.0)
      {
        return std::nullopt;
      }
      // Agrees with what this camera measured
      if ((camera.project(point) - observation.pixel).norm() > VioConstants::kOutlierThresholdPx)
      {
        return std::nullopt;
      }
    }
    return point;
  }

  // Once per keyframe: records its sightings of unknown tracks, drops lost tracks,
  // and returns (and forgets) the tracks with enough parallax that triangulate.
  std::vector<NewLandmark> LandmarkManager::updateTracks(std::size_t keyframe, const gtsam::Pose3 &T_wc,
                                                        const std::vector<Observation> &observations)
  {
    // 1. Record, and remember which tracks this keyframe saw.
    std::set<std::size_t> seen;
    for (const Observation &observation : observations)
    {
      pending_[observation.landmark].push_back({keyframe, T_wc, observation.pixel});
      seen.insert(observation.landmark);
    }

    // 2. Lost tracks never come back.
    for (auto it = pending_.begin(); it != pending_.end();)
    {
      it = seen.count(it->first) ? std::next(it) : pending_.erase(it);
    }

    // 3. Enough parallax -> triangulate -> promote (or drop a bad track).
    const double min_angle = VioConstants::kMinTriangulationAngleDeg * M_PI / 180.0;
    std::vector<NewLandmark> created;
    for (auto it = pending_.begin(); it != pending_.end();)
    {
      const std::vector<TrackObservation> &track = it->second;
      const TrackObservation &newest = track.back();
      const bool enough_parallax = std::any_of(track.begin(), track.end() - 1, [&](const TrackObservation &earlier)
                                               { return rayAngle(*K_, earlier, newest) >= min_angle; });
      if (!enough_parallax)
      {
        ++it;
        continue;
      }
      if (const std::optional<gtsam::Point3> position = triangulateTrack(K_, track))
      {
        NewLandmark landmark{it->first, *position, {}};
        for (const TrackObservation &seen_from : track)
        {
          landmark.observations.push_back({seen_from.keyframe, it->first, seen_from.pixel});
        }
        created.push_back(std::move(landmark));
      }
      it = pending_.erase(it);
    }
    return created;
  }

} // namespace gtsam_vio
