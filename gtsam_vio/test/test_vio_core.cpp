/**
 * @file test_vio_core.cpp
 * @brief The per-keyframe pipeline behind one call (lesson 8.3).
 *
 * @details
 * The traverse scene of lesson 8.2: 60 keyframes flying sideways, so every
 * bootstrap landmark leaves the view and the flight depends on new landmarks.
 *
 * @par Pass criteria
 * - initialize() queues keyframe 1's non-landmark tracks in the LandmarkManager.
 * - addKeyframe() gives known landmarks to the smoother (observations_used) and
 *   the rest to the LandmarkManager.
 * - Too few known landmarks: throws, and neither the smoother nor the
 *   LandmarkManager changes.
 * - The whole traverse through VioCore alone: all 60 keyframes, poses within
 *   1 cm (exact pixels) and drift below 1 % of the distance (0.5 px noise).
 * - Lesson 8.3b: with 20 % wrong matches the traverse still completes, the gate
 *   reports removals in KeyframeStats, and drift stays below 1 %.
 */
#include <gtest/gtest.h>

#include <set>
#include <stdexcept>
#include <vector>

#include "gtsam_vio/vio_core.hpp"
#include "synthetic_scene.hpp"

using namespace gtsam_vio;
using namespace gtsam_vio::testing;

namespace
{

  /// All observations of keyframes 0 and 1.
  std::vector<Observation> bootstrapObservations(const SyntheticScene & scene)
  {
    std::vector<Observation> observations = observationsOf(scene, 0);
    const std::vector<Observation> second = observationsOf(scene, 1);
    observations.insert(observations.end(), second.begin(), second.end());
    return observations;
  }

  /// Initializes `core` with the true bootstrap poses and landmark guesses 0.3 off.
  void bootstrap(VioCore & core, const SyntheticScene & scene)
  {
    core.initialize(keyframeTime(0), scene.true_poses[0], keyframeTime(1), scene.true_poses[1],
                    bootstrapGuesses(scene, 0.3), bootstrapObservations(scene));
  }

  /// Ids of the bootstrap landmarks.
  std::set<std::size_t> bootstrapIds(const SyntheticScene & scene)
  {
    const std::vector<std::size_t> ids = bootstrapLandmarks(scene);
    return {ids.begin(), ids.end()};
  }

  /// Flies keyframes 2.. through VioCore; returns how many keyframes completed.
  std::size_t fly(VioCore & core, const SyntheticScene & scene, std::size_t & created, std::size_t * removed = nullptr)
  {
    Perturber perturber(17);
    created = 0;
    for (std::size_t k = 2; k < scene.true_poses.size(); ++k)
    {
      // Pose guess as the frontend's PnP would give it: last estimate moved by the true motion, a little off.
      const gtsam::Pose3 motion = scene.true_poses[k - 1].between(scene.true_poses[k]);
      const gtsam::Pose3 guess = perturber.pose(core.backend().pose(k - 1) * motion, 0.01, 0.02);
      try
      {
        const KeyframeStats stats = core.addKeyframe(k, keyframeTime(k), guess, observationsOf(scene, k));
        created += stats.landmarks_created;
        if (removed) *removed += stats.outliers_removed;
      }
      catch (const std::runtime_error &)
      {
        return k;
      }
    }
    return scene.true_poses.size();
  }

} // namespace

TEST(VioCore, InitializeQueuesTheOtherTracksOfKeyframe1)
{
  const SyntheticScene scene = makeTraverseScene();
  VioCore core(scene.K, 2.0);
  bootstrap(core, scene);

  // Keyframe 1's tracks that are not bootstrap landmarks (seen by keyframe 1 only)
  // have one sighting each: they wait. Keyframe 0-only tracks were lost by keyframe 1.
  const std::set<std::size_t> landmarks = bootstrapIds(scene);
  std::size_t expected = 0;
  for (const Observation & o : observationsOf(scene, 1))
  {
    if (!landmarks.count(o.landmark))
    {
      ++expected;
      EXPECT_TRUE(core.landmarkManager().isPending(o.landmark)) << "track " << o.landmark;
    }
  }
  ASSERT_GT(expected, 0u);
  EXPECT_EQ(core.landmarkManager().numPending(), expected);
  EXPECT_EQ(core.backend().numLandmarks(), landmarks.size());
}

TEST(VioCore, AddKeyframeSplitsKnownAndUnknown)
{
  const SyntheticScene scene = makeTraverseScene();
  VioCore core(scene.K, 2.0);
  bootstrap(core, scene);

  const std::vector<Observation> observations = observationsOf(scene, 2);
  std::size_t known = 0;
  for (const Observation & o : observations)
  {
    known += core.backend().hasLandmark(o.landmark) ? 1 : 0;
  }
  ASSERT_LT(known, observations.size()) << "test needs some unknown tracks in keyframe 2";

  const KeyframeStats stats = core.addKeyframe(2, keyframeTime(2), scene.true_poses[2], observations);
  EXPECT_EQ(stats.observations_used, known);
  EXPECT_TRUE(core.backend().hasPose(2));
  for (const Observation & o : observations)
  {
    // Every track of keyframe 2 is now either a landmark or waiting.
    EXPECT_TRUE(core.backend().hasLandmark(o.landmark) || core.landmarkManager().isPending(o.landmark))
      << "track " << o.landmark;
  }
}

TEST(VioCore, RefusedKeyframeChangesNothing)
{
  const SyntheticScene scene = makeTraverseScene();
  VioCore core(scene.K, 2.0);
  bootstrap(core, scene);

  // Keep 3 known observations (below kMinKeyframeObservations) and all unknown ones.
  std::vector<Observation> few;
  std::size_t known = 0;
  for (const Observation & o : observationsOf(scene, 2))
  {
    if (!core.backend().hasLandmark(o.landmark))
    {
      few.push_back(o);
    }
    else if (known < 3)
    {
      few.push_back(o);
      ++known;
    }
  }
  const std::size_t pending_before = core.landmarkManager().numPending();

  EXPECT_THROW(core.addKeyframe(2, keyframeTime(2), scene.true_poses[2], few), std::runtime_error);
  EXPECT_FALSE(core.backend().hasPose(2));
  EXPECT_EQ(core.landmarkManager().numPending(), pending_before);
}

TEST(VioCore, AddKeyframeBeforeInitializeThrows)
{
  const SyntheticScene scene = makeTraverseScene();
  VioCore core(scene.K, 2.0);
  EXPECT_THROW(core.addKeyframe(2, keyframeTime(2), scene.true_poses[2], observationsOf(scene, 2)),
               std::logic_error);
}

TEST(VioCore, FliesTheTraverse)
{
  const SyntheticScene scene = makeTraverseScene();
  VioCore core(scene.K, 2.0);
  bootstrap(core, scene);
  std::size_t created = 0;

  ASSERT_EQ(fly(core, scene, created), 60u);
  EXPECT_GT(created, 150u);
  for (std::size_t k = 0; k < 60; ++k)
  {
    if (!core.backend().hasPose(k)) continue;
    EXPECT_LT((core.backend().pose(k).translation() - scene.true_poses[k].translation()).norm(), 0.01)
      << "keyframe " << k;
  }
}

TEST(VioCore, DriftStaysBelowOnePercent)
{
  SyntheticScene scene = makeTraverseScene();
  addPixelNoise(scene, 0.5);
  VioCore core(scene.K, 2.0);
  bootstrap(core, scene);
  std::size_t created = 0;

  ASSERT_EQ(fly(core, scene, created), 60u);
  const double distance = (scene.true_poses[59].translation() - scene.true_poses[0].translation()).norm();
  for (std::size_t k = 0; k < 60; ++k)
  {
    if (!core.backend().hasPose(k)) continue;
    EXPECT_LT((core.backend().pose(k).translation() - scene.true_poses[k].translation()).norm(), 0.01 * distance)
      << "keyframe " << k;
  }
}

TEST(VioCore, WrongMatchesAreGated)
{
  SyntheticScene scene = makeTraverseScene();
  addPixelNoise(scene, 0.5);
  addWrongMatches(scene, 0.20);
  VioCore core(scene.K, 2.0);
  bootstrap(core, scene);
  std::size_t created = 0, removed = 0;

  ASSERT_EQ(fly(core, scene, created, &removed), 60u);
  EXPECT_GT(removed, 200u);
  const double distance = (scene.true_poses[59].translation() - scene.true_poses[0].translation()).norm();
  for (std::size_t k = 0; k < 60; ++k)
  {
    if (!core.backend().hasPose(k)) continue;
    EXPECT_LT((core.backend().pose(k).translation() - scene.true_poses[k].translation()).norm(), 0.01 * distance)
      << "keyframe " << k;
  }
}
