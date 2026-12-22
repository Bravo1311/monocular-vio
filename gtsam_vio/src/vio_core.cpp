#include "gtsam_vio/vio_core.hpp"

#include <utility>

namespace gtsam_vio
{

  // Constructor: both members share the calibration.
  VioCore::VioCore(gtsam::Cal3_S2::shared_ptr K, double lag_s)
      : ba_(K, lag_s),
        manager_(K)
  {
  }

  // Bootstrap: smoother first (it decides which tracks are landmarks), then each
  // bootstrap keyframe's remaining tracks go to the waiting room, oldest first,
  // exactly as addKeyframe() would hand them over.
  void VioCore::initialize(double t0, const gtsam::Pose3 &T_wc0, double t1, const gtsam::Pose3 &T_wc1,
                           const std::map<std::size_t, gtsam::Point3> &landmark_guesses,
                           const std::vector<Observation> &observations)
  {
    ba_.initialize(t0, T_wc0, t1, T_wc1, landmark_guesses, observations);

    for (const auto &[keyframe, t] : {std::pair<std::size_t, double>{0, t0}, {1, t1}})
    {
      std::vector<Observation> of_keyframe;
      for (const Observation &obs : observations)
      {
        if (obs.keyframe == keyframe)
        {
          of_keyframe.push_back(obs);
        }
      }
      const SplitObservations split = splitObservations(of_keyframe);
      ba_.addLandmarks(t, manager_.updateTracks(keyframe, ba_.pose(keyframe), split.unknown));
    }
  }

  // Sorts each observation into known (its landmark has an L(j) in the window)
  // or unknown (a track that is not a landmark yet, or no longer one).
  VioCore::SplitObservations VioCore::splitObservations(const std::vector<Observation> &observations) const
  {
    SplitObservations split;

    for (const Observation &obs : observations)
    {
      if (ba_.hasLandmark(obs.landmark))
        split.known.push_back(obs);
      else
        split.unknown.push_back(obs);
    }

    return split;
  }

  // The per-keyframe pipeline: split, add the pose, remove its wrong matches,
  // update the waiting room with the OPTIMIZED pose, add whatever became triangulable.
  KeyframeStats VioCore::addKeyframe(std::size_t keyframe, double t, const gtsam::Pose3 &pose_guess,
                                     const std::vector<Observation> &observations)
  {
    KeyframeStats stats;

    SplitObservations split = splitObservations(observations);
    stats.observations_used = ba_.addPose(keyframe, t, pose_guess, split.known);

    stats.outliers_removed = ba_.removeOutliersOf(keyframe).size();

    std::vector<NewLandmark> landmarks = manager_.updateTracks(keyframe, ba_.pose(keyframe), split.unknown);

    stats.landmarks_created = ba_.addLandmarks(t, landmarks);

    return stats;
  }

} // namespace gtsam_vio
