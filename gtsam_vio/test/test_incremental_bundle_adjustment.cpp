/**
 * @file test_incremental_bundle_adjustment.cpp
 * @brief ISAM2 bundle adjustment fed one keyframe at a time, on a synthetic scene.
 *
 * @details
 * Six cameras 0.3 units apart observe 80 landmarks. The bootstrap pair
 * (keyframes 0 and 1) is anchored at its true poses; the landmarks both of them
 * see start from perturbed guesses. Keyframes 2-5 then arrive one by one with
 * perturbed pose guesses, as the frontend's PnP would deliver them.
 *
 * @par Pass criteria
 * - initialize() anchors X(0), X(1) and adds exactly the bootstrap landmarks.
 * - addKeyframe() uses only observations of landmarks already in the graph,
 *   and refuses (adding nothing) when too few remain.
 * - With exact pixels the truth is recovered to ~0.1 mm (not to 1e-9: ISAM2
 *   stops relinearizing a variable once its correction drops below
 *   relinearizeThreshold, and settles at error ~4e-5); with 0.5 px noise,
 *   poses come back within 3 cm.
 */
#include <gtest/gtest.h>

#include <stdexcept>

#include "gtsam_vio/incremental_bundle_adjustment.hpp"
#include "synthetic_scene.hpp"

using namespace gtsam_vio;
using namespace gtsam_vio::testing;

namespace
{

  /// Observations of keyframes 0 and 1 together.
  std::vector<Observation> bootstrapObservations(const SyntheticScene & scene)
  {
    std::vector<Observation> observations = observationsOf(scene, 0);
    const std::vector<Observation> second = observationsOf(scene, 1);
    observations.insert(observations.end(), second.begin(), second.end());
    return observations;
  }

  /// Initializes with the true bootstrap poses and landmark guesses `landmark_error` off.
  IncrementalBundleAdjustment initialized(const SyntheticScene & scene, double landmark_error)
  {
    IncrementalBundleAdjustment ba(scene.K);
    ba.initialize(scene.true_poses[0], scene.true_poses[1], bootstrapGuesses(scene, landmark_error),
                  bootstrapObservations(scene));
    return ba;
  }

} // namespace

TEST(IncrementalBundleAdjustment, SceneIsUsable)
{
  // Sanity check of the test scene itself, not of your code.
  const SyntheticScene scene = makeScene();
  ASSERT_GT(bootstrapLandmarks(scene).size(), 40u);
}

TEST(IncrementalBundleAdjustment, InitializeAnchorsTheBootstrapPair)
{
  const SyntheticScene scene = makeScene();
  const IncrementalBundleAdjustment ba = initialized(scene, 0.3);

  EXPECT_TRUE(ba.isInitialized());
  EXPECT_EQ(ba.numLandmarks(), bootstrapLandmarks(scene).size());
  EXPECT_TRUE(ba.pose(0).equals(scene.true_poses[0], 1e-6));
  EXPECT_TRUE(ba.pose(1).equals(scene.true_poses[1], 1e-6));
}

TEST(IncrementalBundleAdjustment, InitializeTwiceThrows)
{
  const SyntheticScene scene = makeScene();
  IncrementalBundleAdjustment ba = initialized(scene, 0.3);
  EXPECT_THROW(ba.initialize(scene.true_poses[0], scene.true_poses[1], {}, {}), std::logic_error);
}

TEST(IncrementalBundleAdjustment, AddKeyframeBeforeInitializeThrows)
{
  const SyntheticScene scene = makeScene();
  IncrementalBundleAdjustment ba(scene.K);
  EXPECT_THROW(ba.addKeyframe(2, scene.true_poses[2], observationsOf(scene, 2)), std::logic_error);
}

TEST(IncrementalBundleAdjustment, AddKeyframeUsesOnlyLandmarksInTheGraph)
{
  const SyntheticScene scene = makeScene();
  IncrementalBundleAdjustment ba = initialized(scene, 0.3);

  const std::vector<Observation> observations = observationsOf(scene, 2);
  std::size_t usable = 0;
  for (const Observation & o : observations) usable += ba.hasLandmark(o.landmark) ? 1 : 0;
  ASSERT_LT(usable, observations.size()); // keyframe 2 does see some new landmarks

  EXPECT_EQ(ba.addKeyframe(2, scene.true_poses[2], observations), usable);
  EXPECT_EQ(ba.numLandmarks(), bootstrapLandmarks(scene).size()); // no landmark added
}

TEST(IncrementalBundleAdjustment, TooFewObservationsThrowsAndAddsNothing)
{
  const SyntheticScene scene = makeScene();
  IncrementalBundleAdjustment ba = initialized(scene, 0.3);

  std::vector<Observation> few;
  for (const Observation & o : observationsOf(scene, 2))
  {
    if (ba.hasLandmark(o.landmark) && few.size() < 3) few.push_back(o);
  }
  EXPECT_THROW(ba.addKeyframe(2, scene.true_poses[2], few), std::runtime_error);
  EXPECT_ANY_THROW(ba.pose(2)); // X(2) must not be in the graph
}

TEST(IncrementalBundleAdjustment, RecoversTheTruthKeyframeByKeyframe)
{
  const SyntheticScene scene = makeScene();
  IncrementalBundleAdjustment ba = initialized(scene, 0.3);
  Perturber perturber(17);

  for (std::size_t k = 2; k < scene.true_poses.size(); ++k)
  {
    // Up to ~3 degrees and 0.1 units off, like an imperfect PnP pose.
    ba.addKeyframe(k, perturber.pose(scene.true_poses[k], 0.05, 0.1), observationsOf(scene, k));
  }
  ba.refine(5);

  // Started ~1e3 away (see the initial guesses); ISAM2 settles near 4e-5, a
  // residual of ~0.0003 px per measurement. Batch LM would reach ~1e-20.
  EXPECT_LT(ba.error(), 1e-3);
  for (std::size_t k = 0; k < scene.true_poses.size(); ++k)
  {
    EXPECT_TRUE(ba.pose(k).equals(scene.true_poses[k], 1e-4)) << "keyframe " << k;
  }
  for (std::size_t j : bootstrapLandmarks(scene))
  {
    EXPECT_LT((ba.landmark(j) - scene.true_landmarks[j]).norm(), 1e-3) << "landmark " << j;
  }
}

TEST(IncrementalBundleAdjustment, NoisyPixelsGiveCentimetreLevelPoses)
{
  SyntheticScene scene = makeScene();
  addPixelNoise(scene, 0.5);
  IncrementalBundleAdjustment ba = initialized(scene, 0.3);
  Perturber perturber(17);

  for (std::size_t k = 2; k < scene.true_poses.size(); ++k)
  {
    ba.addKeyframe(k, perturber.pose(scene.true_poses[k], 0.05, 0.1), observationsOf(scene, k));
  }
  ba.refine(5);

  for (std::size_t k = 0; k < scene.true_poses.size(); ++k)
  {
    const double position_error = (ba.pose(k).translation() - scene.true_poses[k].translation()).norm();
    EXPECT_LT(position_error, 0.03) << "keyframe " << k;
  }
}
