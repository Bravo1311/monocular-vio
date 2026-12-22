/**
 * @file test_landmark_manager.cpp
 * @brief When and where new landmarks are born (lesson 8.1).
 *
 * @details
 * Small hand-built geometries with known answers: cameras looking along +z,
 * points a few units ahead, pixels from exact projection.
 *
 * @par Pass criteria
 * - rayAngle(): the parallax angle for a sideways move; zero for a pure rotation.
 * - triangulateTrack(): recovers the point; rejects single observations, points
 *   behind the cameras and tracks containing a wrong match.
 * - LandmarkManager: a track waits while parallax is small, is created with all
 *   its observations once it is large enough, and lost tracks are dropped.
 */
#include <gtest/gtest.h>

#include <cmath>

#include <gtsam/geometry/PinholeCamera.h>

#include "gtsam_vio/landmark_manager.hpp"

using namespace gtsam_vio;

namespace
{

  const auto kK = std::make_shared<gtsam::Cal3_S2>(458.0, 458.0, 0.0, 376.0, 240.0);

  /// Camera at (x, 0, 0) looking along +z, turned by `yaw_rad` about the y axis.
  gtsam::Pose3 cameraAt(double x, double yaw_rad = 0.0)
  {
    return gtsam::Pose3(gtsam::Rot3::Ry(yaw_rad), gtsam::Point3(x, 0.0, 0.0));
  }

  /// Exact observation of `point` by keyframe `k` at pose `T_wc`.
  TrackObservation see(std::size_t k, const gtsam::Pose3 & T_wc, const gtsam::Point3 & point)
  {
    return {k, T_wc, gtsam::PinholeCamera<gtsam::Cal3_S2>(T_wc, *kK).project(point)};
  }

  /// The same as an Observation of track `id`, for LandmarkManager::updateTracks.
  Observation observe(std::size_t k, std::size_t id, const gtsam::Pose3 & T_wc, const gtsam::Point3 & point)
  {
    return {k, id, see(k, T_wc, point).pixel};
  }

  double degrees(double radians) { return radians * 180.0 / M_PI; }

} // namespace

// ------------------------------------------------------------------ rayAngle

// Cameras 0.3 apart, point 6 ahead in the middle: each ray leans atan(0.15 / 6)
// inwards, so they meet at 2 * atan(0.025) = 2.864 deg.
TEST(RayAngle, SidewaysMoveGivesParallax)
{
  const gtsam::Point3 point(0.15, 0.0, 6.0);
  const double angle = rayAngle(*kK, see(0, cameraAt(0.0), point), see(1, cameraAt(0.3), point));
  EXPECT_NEAR(degrees(angle), 2.0 * degrees(std::atan(0.025)), 1e-6);
}

// Same position, camera turned by 10 degrees: the pixel moves a lot (~80 px),
// but the ray in the world is the same line, so there is no parallax.
TEST(RayAngle, PureRotationGivesNoParallax)
{
  const gtsam::Point3 point(0.5, 0.2, 5.0);
  const double angle = rayAngle(*kK, see(0, cameraAt(0.0), point), see(1, cameraAt(0.0, 10.0 * M_PI / 180.0), point));
  EXPECT_NEAR(angle, 0.0, 1e-7);
}

TEST(RayAngle, IsSymmetric)
{
  const gtsam::Point3 point(-1.0, 0.4, 4.0);
  const TrackObservation a = see(0, cameraAt(0.0, 0.05), point);
  const TrackObservation b = see(1, cameraAt(0.5, -0.02), point);
  EXPECT_GT(rayAngle(*kK, a, b), 0.01);
  EXPECT_NEAR(rayAngle(*kK, a, b), rayAngle(*kK, b, a), 1e-12);
}

// ----------------------------------------------------------- triangulateTrack

TEST(TriangulateTrack, RecoversThePoint)
{
  const gtsam::Point3 point(0.7, -0.3, 5.0);
  const std::vector<TrackObservation> track{see(0, cameraAt(0.0), point), see(1, cameraAt(0.3), point),
                                            see(2, cameraAt(0.6, 0.03), point)};
  const std::optional<gtsam::Point3> result = triangulateTrack(kK, track);
  ASSERT_TRUE(result.has_value());
  EXPECT_LT((*result - point).norm(), 1e-6);
}

TEST(TriangulateTrack, RejectsASingleObservation)
{
  EXPECT_FALSE(triangulateTrack(kK, {see(0, cameraAt(0.0), gtsam::Point3(0.0, 0.0, 5.0))}).has_value());
}

// Pixels computed with the pinhole formula from a point BEHIND both cameras
// (dividing by a negative depth flips it into the image). The rays still meet,
// but behind the cameras: no real point can produce these pixels.
TEST(TriangulateTrack, RejectsAPointBehindTheCameras)
{
  const gtsam::Point3 behind(0.4, 0.2, -5.0);
  std::vector<TrackObservation> track;
  for (std::size_t k = 0; k < 2; ++k)
  {
    const gtsam::Pose3 T_wc = cameraAt(0.3 * static_cast<double>(k));
    const gtsam::Point3 p = T_wc.transformTo(behind);
    track.push_back({k, T_wc, kK->uncalibrate(gtsam::Point2(p.x() / p.z(), p.y() / p.z()))});
  }
  EXPECT_FALSE(triangulateTrack(kK, track).has_value());
}

// The third observation is a wrong match, 25 px off. Triangulated, the point
// cannot agree with all three pixels: some reprojection error is far above 2.45 px.
TEST(TriangulateTrack, RejectsATrackWithAWrongMatch)
{
  const gtsam::Point3 point(0.2, 0.1, 5.0);
  std::vector<TrackObservation> track{see(0, cameraAt(0.0), point), see(1, cameraAt(0.3), point),
                                      see(2, cameraAt(0.6), point)};
  track[2].pixel += gtsam::Point2(25.0, 0.0);
  EXPECT_FALSE(triangulateTrack(kK, track).has_value());
}

// ------------------------------------------------------------ LandmarkManager

// Keyframes 1 cm apart: the rays of a point 5 ahead differ by ~0.1 deg, far
// below 1.5 deg. The track waits. At 25 cm from the first keyframe (~2.9 deg)
// it is created, with all its observations, at the right place.
TEST(LandmarkManager, WaitsForParallaxThenCreatesTheLandmark)
{
  const gtsam::Point3 point(0.1, -0.2, 5.0);
  LandmarkManager manager(kK);

  for (std::size_t k = 0; k < 3; ++k)
  {
    const gtsam::Pose3 T_wc = cameraAt(0.01 * static_cast<double>(k));
    EXPECT_TRUE(manager.updateTracks(k, T_wc, {observe(k, 7, T_wc, point)}).empty()) << "keyframe " << k;
    EXPECT_TRUE(manager.isPending(7));
  }

  const gtsam::Pose3 far = cameraAt(0.25);
  const std::vector<NewLandmark> created = manager.updateTracks(3, far, {observe(3, 7, far, point)});
  ASSERT_EQ(created.size(), 1u);
  EXPECT_EQ(created[0].id, 7u);
  EXPECT_LT((created[0].position - point).norm(), 1e-6);
  ASSERT_EQ(created[0].observations.size(), 4u);
  EXPECT_EQ(created[0].observations.front().keyframe, 0u);
  EXPECT_EQ(created[0].observations.back().keyframe, 3u);
  EXPECT_FALSE(manager.isPending(7));
}

// A pure rotation never creates a landmark, however large the turn.
TEST(LandmarkManager, RotationAloneNeverCreatesALandmark)
{
  const gtsam::Point3 point(0.0, 0.0, 5.0);
  LandmarkManager manager(kK);
  for (std::size_t k = 0; k < 5; ++k)
  {
    const gtsam::Pose3 T_wc = cameraAt(0.0, 0.03 * static_cast<double>(k));
    EXPECT_TRUE(manager.updateTracks(k, T_wc, {observe(k, 3, T_wc, point)}).empty()) << "keyframe " << k;
  }
  EXPECT_TRUE(manager.isPending(3));
}

// Track 5 is not in keyframe 1: KLT lost it. It must be forgotten, not kept forever.
TEST(LandmarkManager, LostTracksAreDropped)
{
  const gtsam::Point3 a(0.0, 0.0, 5.0), b(1.0, 0.0, 6.0);
  LandmarkManager manager(kK);
  manager.updateTracks(0, cameraAt(0.0), {observe(0, 4, cameraAt(0.0), a), observe(0, 5, cameraAt(0.0), b)});
  ASSERT_EQ(manager.numPending(), 2u);

  manager.updateTracks(1, cameraAt(0.01), {observe(1, 4, cameraAt(0.01), a)});
  EXPECT_TRUE(manager.isPending(4));
  EXPECT_FALSE(manager.isPending(5));
  EXPECT_EQ(manager.numPending(), 1u);
}

// A track with enough parallax that fails triangulation is dropped, not
// returned and not kept. The second view is a wrong match, 25 px off
// vertically: with a sideways baseline, the true pixel can only move
// horizontally, so no point fits both views.
TEST(LandmarkManager, BadTracksAreDropped)
{
  const gtsam::Point3 point(0.2, 0.0, 5.0);
  LandmarkManager manager(kK);
  manager.updateTracks(0, cameraAt(0.0), {observe(0, 10, cameraAt(0.0), point)});

  Observation wrong = observe(1, 10, cameraAt(0.3), point); // ~3.4 deg of parallax
  wrong.pixel += gtsam::Point2(0.0, 25.0);
  EXPECT_TRUE(manager.updateTracks(1, cameraAt(0.3), {wrong}).empty());
  EXPECT_FALSE(manager.isPending(10));
}
