/**
 * @file landmark_manager.hpp
 * @brief Decides when a new feature track becomes a landmark, and where it is.
 *
 * Lesson 8.1. The frontend's KLT tracks keep appearing as the camera moves.
 * A track can only become a landmark L(j) once it has been seen from two
 * keyframes far enough apart: with too little parallax, its depth is unknown.
 * The LandmarkManager collects the keyframe observations of tracks that are
 * not landmarks yet, and hands back each one whose viewing rays have opened up
 * to VioConstants::kMinTriangulationAngleDeg, with a triangulated position.
 *
 * Pure geometry: no factor graph. Lesson 8.2 feeds its output to the smoother.
 */
#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <vector>

#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/Pose3.h>

#include "gtsam_vio/types.hpp"
#include "gtsam_vio/vio_params.hpp"

namespace gtsam_vio
{

  /// One keyframe's view of a track: where the camera was, and where it saw the track.
  struct TrackObservation
  {
    std::size_t keyframe; ///< Keyframe index k.
    gtsam::Pose3 T_wc;    ///< Camera pose of keyframe k when it was recorded (camera -> world).
    gtsam::Point2 pixel;  ///< Undistorted pixel (u, v) [px].
  };

  /// A track that has become triangulable: its position and every keyframe observation of it.
  struct NewLandmark
  {
    std::size_t id;                        ///< Track id = landmark index j.
    gtsam::Point3 position;                ///< Triangulated position (world) [map units].
    std::vector<Observation> observations; ///< One per keyframe that saw it, oldest first.
  };

  /**
   * @brief Angle between the viewing rays of two observations of the same point [rad].
   *
   * A ray starts at the camera centre and goes through the pixel. Its direction
   * in the world: R_wc * K^-1 * (u, v, 1). Rotating the camera alone does not
   * change the angle; only moving it does (parallax).
   */
  double rayAngle(const gtsam::Cal3_S2 & K, const TrackObservation & a, const TrackObservation & b);

  /**
   * @brief Triangulates a track from all its observations, or rejects it.
   *
   * Rejected (std::nullopt) when:
   * - fewer than 2 observations;
   * - triangulation fails (degenerate geometry; GTSAM throws);
   * - the point is not in front of every camera (positive depth);
   * - any observation reprojects worse than VioConstants::kOutlierThresholdPx
   *   (a wrong match somewhere in the track).
   */
  std::optional<gtsam::Point3> triangulateTrack(const gtsam::Cal3_S2::shared_ptr & K,
                                                const std::vector<TrackObservation> & track);

  /**
   * @brief Keeps the observations of tracks that are not landmarks yet.
   *
   * @par Usage, once per keyframe
   * @code
   *   // observations: this keyframe's observations of tracks NOT yet in the graph
   *   for (const NewLandmark & landmark : manager.updateTracks(k, T_wc_k, observations)) { ... }
   * @endcode
   */
  class LandmarkManager
  {
  public:
    explicit LandmarkManager(gtsam::Cal3_S2::shared_ptr K) : K_(std::move(K)) {}

    /**
     * @brief Records one keyframe and returns the tracks that became landmarks.
     *
     * 1. Appends each observation to its track's history.
     * 2. Drops tracks that this keyframe does not observe: a KLT track that is
     *    lost never comes back (a re-detected corner gets a new id).
     * 3. For each observed track, if the ray of this observation makes at least
     *    kMinTriangulationAngleDeg with the ray of ANY earlier observation,
     *    triangulates it; on success it is returned and stops being pending; a
     *    track that fails triangulation is dropped (bad track).
     *
     * @param keyframe Index of the keyframe.
     * @param T_wc The keyframe's camera pose (best current estimate).
     * @param observations Its observations of tracks that are not landmarks yet
     *                     (Observation::landmark = track id).
     */
    std::vector<NewLandmark> updateTracks(std::size_t keyframe, const gtsam::Pose3 & T_wc,
                                         const std::vector<Observation> & observations);

    /// True if track `id` is waiting for enough parallax.
    bool isPending(std::size_t id) const { return pending_.count(id) > 0; }

    /// Number of tracks waiting for enough parallax.
    std::size_t numPending() const { return pending_.size(); }

  private:
    gtsam::Cal3_S2::shared_ptr K_;
    std::map<std::size_t, std::vector<TrackObservation>> pending_; ///< Track id -> its observations, oldest first.
  };

} // namespace gtsam_vio
