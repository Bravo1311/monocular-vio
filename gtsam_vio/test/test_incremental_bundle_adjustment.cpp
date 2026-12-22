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
 * - addPose() uses only observations of landmarks already in the graph,
 *   and refuses (adding nothing) when too few remain.
 * - With exact pixels the truth is recovered to ~0.1 mm (not to 1e-9: ISAM2
 *   stops relinearizing a variable once its correction drops below
 *   relinearizeThreshold, and settles at error ~4e-5); with 0.5 px noise,
 *   poses come back within 3 cm.
 * - Lesson 7.4 (fixed-lag window, 2 s): on a 30-keyframe flight, old poses are
 *   marginalized and the window stays ~10 poses; landmarks stay while they are
 *   seen and leave once unseen for longer than the window; accuracy holds after
 *   the gauge-fixing keyframes 0 and 1 have been marginalized.
 * - Lesson 7.5 (outliers): with Huber pixel noise, 1 % and 10 % wrong matches
 *   (20-80 px) leave the window at centimetre level (with a plain Gaussian, 1 %
 *   already throws: a landmark is pushed behind the cameras); findOutliers()
 *   flags the wrong matches in the window and nothing on clean data.
 * - Lesson 8.2 (new landmarks): addLandmarks() skips known landmarks and
 *   landmarks with fewer than 2 views in the window; on a 60-keyframe traverse
 *   where every bootstrap landmark leaves the view, the bootstrap landmarks
 *   alone run out, while LandmarkManager + addLandmarks keep the flight going
 *   (exact pixels: < 1 cm; 0.5 px noise: drift < 1 % of the distance).
 * - Lesson 8.3b (outlier gate): removeOutliersOf(k) right after addPose(k)
 *   removes nothing on clean data, only touches keyframe k, removes mostly
 *   wrong matches (and nearly all of them), and keeps 20-30 % wrong matches at ~1 cm where Huber
 *   alone crashes or drifts.
 * - Lesson 7.3 (gauge): exactly 7 DOF are fixed. An imperfect bootstrap pose
 *   for X(1) gets corrected (only its distance to X(0) is held), and the map
 *   is as accurate as with a perfect bootstrap. Without any anchor, ISAM2
 *   cannot solve at all.
 */
#include <gtest/gtest.h>

#include <set>
#include <stdexcept>

#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/slam/ProjectionFactor.h>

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
    ba.initialize(keyframeTime(0), scene.true_poses[0], keyframeTime(1), scene.true_poses[1], bootstrapGuesses(scene, landmark_error),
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
  // X(1) is not frozen (lesson 7.3): only its distance to X(0), the scale, is held.
  EXPECT_NEAR((ba.pose(1).translation() - ba.pose(0).translation()).norm(), 0.3, 1e-3);
}

TEST(IncrementalBundleAdjustment, InitializeTwiceThrows)
{
  const SyntheticScene scene = makeScene();
  IncrementalBundleAdjustment ba = initialized(scene, 0.3);
  EXPECT_THROW(ba.initialize(keyframeTime(0), scene.true_poses[0], keyframeTime(1), scene.true_poses[1], {}, {}), std::logic_error);
}

TEST(IncrementalBundleAdjustment, AddPoseBeforeInitializeThrows)
{
  const SyntheticScene scene = makeScene();
  IncrementalBundleAdjustment ba(scene.K);
  EXPECT_THROW(ba.addPose(2, keyframeTime(2), scene.true_poses[2], observationsOf(scene, 2)), std::logic_error);
}

TEST(IncrementalBundleAdjustment, AddPoseUsesOnlyLandmarksInTheGraph)
{
  const SyntheticScene scene = makeScene();
  IncrementalBundleAdjustment ba = initialized(scene, 0.3);

  const std::vector<Observation> observations = observationsOf(scene, 2);
  std::size_t usable = 0;
  for (const Observation & o : observations) usable += ba.hasLandmark(o.landmark) ? 1 : 0;
  ASSERT_LT(usable, observations.size()); // keyframe 2 does see some new landmarks

  EXPECT_EQ(ba.addPose(2, keyframeTime(2), scene.true_poses[2], observations), usable);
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
  EXPECT_THROW(ba.addPose(2, keyframeTime(2), scene.true_poses[2], few), std::runtime_error);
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
    ba.addPose(k, keyframeTime(k), perturber.pose(scene.true_poses[k], 0.05, 0.1), observationsOf(scene, k));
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
    ba.addPose(k, keyframeTime(k), perturber.pose(scene.true_poses[k], 0.05, 0.1), observationsOf(scene, k));
  }
  ba.refine(5);

  for (std::size_t k = 0; k < scene.true_poses.size(); ++k)
  {
    const double position_error = (ba.pose(k).translation() - scene.true_poses[k].translation()).norm();
    EXPECT_LT(position_error, 0.03) << "keyframe " << k;
  }
}

// ---------------------------------------------------------------- lesson 7.3

// Not a test of your code: shows what the anchors are for. Projection factors
// alone are unchanged if the whole scene is moved, rotated or scaled, so the
// linear system has no unique solution and ISAM2 refuses it.
TEST(Gauge, WithoutAnchorsIsam2CannotSolve)
{
  const SyntheticScene scene = makeScene();
  gtsam::NonlinearFactorGraph graph;
  gtsam::Values values;
  values.insert(X(0), scene.true_poses[0]);
  values.insert(X(1), scene.true_poses[1]);
  for (const auto & [j, position] : bootstrapGuesses(scene, 0.0)) values.insert(L(j), position);
  for (const Observation & o : bootstrapObservations(scene))
  {
    if (values.exists(L(o.landmark)))
    {
      graph.emplace_shared<gtsam::GenericProjectionFactor<gtsam::Pose3, gtsam::Point3, gtsam::Cal3_S2>>(
        o.pixel, gtsam::noiseModel::Isotropic::Sigma(2, 1.0), X(o.keyframe), L(o.landmark), scene.K);
    }
  }
  gtsam::ISAM2 isam;
  EXPECT_THROW(isam.update(graph, values), gtsam::IndeterminantLinearSystemException);
}

// The bootstrap pose of X(1) comes from the essential matrix and is never
// perfect. Only its DISTANCE to X(0) defines the scale; the rest must stay
// free so that later keyframes can correct it.
TEST(Gauge, ImperfectBootstrapPoseIsCorrected)
{
  const SyntheticScene scene = makeScene();
  const gtsam::Pose3 wrong_x1 = wrongBootstrapPose(scene, 0.02, 0.1); // up to ~2 deg rotation, ~10 deg direction
  ASSERT_GT((wrong_x1.translation() - scene.true_poses[1].translation()).norm(), 0.005); // test setup check

  IncrementalBundleAdjustment ba(scene.K);
  ba.initialize(keyframeTime(0), scene.true_poses[0], keyframeTime(1), wrong_x1, bootstrapGuesses(scene, 0.3), bootstrapObservations(scene));
  Perturber perturber(17);
  for (std::size_t k = 2; k < scene.true_poses.size(); ++k)
  {
    ba.addPose(k, keyframeTime(k), perturber.pose(scene.true_poses[k], 0.05, 0.1), observationsOf(scene, k));
  }
  ba.refine(5);

  const double baseline = (ba.pose(1).translation() - ba.pose(0).translation()).norm();
  EXPECT_NEAR(baseline, 0.3, 1e-3) << "the scale (bootstrap baseline length) must be held";
  EXPECT_TRUE(ba.pose(0).equals(scene.true_poses[0], 1e-6)) << "X(0) must be held";
  EXPECT_TRUE(ba.pose(1).equals(scene.true_poses[1], 1e-3)) << "X(1) must move to the truth";
  for (std::size_t k = 2; k < scene.true_poses.size(); ++k)
  {
    EXPECT_TRUE(ba.pose(k).equals(scene.true_poses[k], 1e-3)) << "keyframe " << k;
  }
}

// With noisy pixels too: an imperfect bootstrap must not cost accuracy.
// Freezing X(1) at a pose only 5.6 mm off makes the error grow to ~19 cm by
// keyframe 5; with only the scale held, errors match the perfect-bootstrap case (~1.6 cm).
TEST(Gauge, ImperfectBootstrapDoesNotDistortTheMap)
{
  SyntheticScene scene = makeScene();
  addPixelNoise(scene, 0.5);
  IncrementalBundleAdjustment ba(scene.K);
  ba.initialize(keyframeTime(0), scene.true_poses[0], keyframeTime(1), wrongBootstrapPose(scene, 0.02, 0.1), bootstrapGuesses(scene, 0.3),
                bootstrapObservations(scene));
  Perturber perturber(17);
  for (std::size_t k = 2; k < scene.true_poses.size(); ++k)
  {
    ba.addPose(k, keyframeTime(k), perturber.pose(scene.true_poses[k], 0.05, 0.1), observationsOf(scene, k));
  }
  ba.refine(5);

  for (std::size_t k = 0; k < scene.true_poses.size(); ++k)
  {
    const double position_error = (ba.pose(k).translation() - scene.true_poses[k].translation()).norm();
    EXPECT_LT(position_error, 0.03) << "keyframe " << k;
  }
}

// ---------------------------------------------------------------- lesson 7.4

namespace
{

  /// Flies `scene` through a fresh smoother: bootstrap on keyframes 0 and 1, then
  /// every further keyframe with a perturbed pose guess. `keep` filters the
  /// observations of keyframes >= 2 (default: all).
  template <typename Keep>
  IncrementalBundleAdjustment fly(const SyntheticScene & scene, Keep keep)
  {
    IncrementalBundleAdjustment ba(scene.K, 2.0);
    ba.initialize(keyframeTime(0), scene.true_poses[0], keyframeTime(1), scene.true_poses[1],
                  bootstrapGuesses(scene, 0.3), bootstrapObservations(scene));
    Perturber perturber(17);
    for (std::size_t k = 2; k < scene.true_poses.size(); ++k)
    {
      std::vector<Observation> observations;
      for (const Observation & o : observationsOf(scene, k))
      {
        if (keep(o)) observations.push_back(o);
      }
      ba.addPose(k, keyframeTime(k), perturber.pose(scene.true_poses[k], 0.05, 0.1), observations);
    }
    return ba;
  }

  IncrementalBundleAdjustment fly(const SyntheticScene & scene)
  {
    return fly(scene, [](const Observation &) { return true; });
  }

} // namespace

TEST(FixedLag, FlightSceneIsUsable)
{
  // Sanity check of the test scene itself: the bootstrap landmarks stay in view.
  const SyntheticScene scene = makeFlightScene();
  const std::vector<std::size_t> landmarks = bootstrapLandmarks(scene);
  ASSERT_GT(landmarks.size(), 100u);
  ASSERT_GT(observationsOf(scene, 29).size(), 100u);
}

// The window is 2 s = 10 keyframe intervals: after 30 keyframes (5.8 s), the
// early keyframes must be gone and the window must hold ~10 poses, not 30.
TEST(FixedLag, OldKeyframesAreMarginalized)
{
  const IncrementalBundleAdjustment ba = fly(makeFlightScene());

  EXPECT_FALSE(ba.hasPose(0));
  EXPECT_FALSE(ba.hasPose(15));
  EXPECT_ANY_THROW(ba.pose(0));
  EXPECT_TRUE(ba.hasPose(29));
  EXPECT_GE(ba.numPoses(), 10u);
  EXPECT_LE(ba.numPoses(), 11u);
}

// Every landmark keyframe 29 sees is still in the window, although all of them
// were created at t = 0.2 s, 5.6 s ago. Fails (the flight runs out of usable
// observations around keyframe 12) if landmark timestamps are not refreshed.
TEST(FixedLag, LandmarksStayWhileTheyAreSeen)
{
  const SyntheticScene scene = makeFlightScene();
  const IncrementalBundleAdjustment ba = fly(scene);

  for (const Observation & o : observationsOf(scene, 29))
  {
    EXPECT_TRUE(ba.hasLandmark(o.landmark)) << "landmark " << o.landmark;
  }
}

// Five landmarks are never observed again after the bootstrap (t = 0.2 s): they
// must leave the window once the newest keyframe is more than 2 s later.
TEST(FixedLag, UnseenLandmarksAreMarginalized)
{
  const SyntheticScene scene = makeFlightScene();
  const std::vector<std::size_t> bootstrap = bootstrapLandmarks(scene);
  const std::set<std::size_t> hidden(bootstrap.begin(), bootstrap.begin() + 5);
  const IncrementalBundleAdjustment ba = fly(scene, [&](const Observation & o) { return hidden.count(o.landmark) == 0; });

  for (std::size_t j : hidden)
  {
    EXPECT_FALSE(ba.hasLandmark(j)) << "landmark " << j;
  }
  EXPECT_EQ(ba.numLandmarks(), bootstrap.size() - hidden.size());
}

// Keyframes 0 and 1 carried the gauge anchors (prior + range). After they are
// marginalized, their information lives on as a marginal prior: the solution
// must not drift. With 0.5 px noise, every pose in the window is within 3 cm.
TEST(FixedLag, AccuracyHoldsAfterTheAnchorsAreMarginalized)
{
  SyntheticScene scene = makeFlightScene();
  addPixelNoise(scene, 0.5);
  IncrementalBundleAdjustment ba = fly(scene);
  ba.refine(3);

  ASSERT_FALSE(ba.hasPose(0));
  ASSERT_FALSE(ba.hasPose(1));
  for (std::size_t k = 0; k < scene.true_poses.size(); ++k)
  {
    if (!ba.hasPose(k)) continue;
    const double position_error = (ba.pose(k).translation() - scene.true_poses[k].translation()).norm();
    EXPECT_LT(position_error, 0.03) << "keyframe " << k;
  }
}

// ---------------------------------------------------------------- lesson 7.5

namespace
{

  /// Worst position error over the poses still in the window [map units].
  double worstPoseError(const IncrementalBundleAdjustment & ba, const SyntheticScene & scene)
  {
    double worst = 0.0;
    for (std::size_t k = 0; k < scene.true_poses.size(); ++k)
    {
      if (ba.hasPose(k)) worst = std::max(worst, (ba.pose(k).translation() - scene.true_poses[k].translation()).norm());
    }
    return worst;
  }

} // namespace

// One wrong match in a hundred. With a Gaussian pixel model this throws
// IndeterminantLinearSystemException at keyframe 4: one 50 px residual drives a
// Gauss-Newton step that pushes landmark 53 behind the cameras.
TEST(Robust, OnePercentWrongMatchesDoNotBreakTheSmoother)
{
  SyntheticScene scene = makeFlightScene();
  addPixelNoise(scene, 0.5);
  addWrongMatches(scene, 0.01);
  IncrementalBundleAdjustment ba = fly(scene);
  ba.refine(3);
  EXPECT_LT(worstPoseError(ba, scene), 0.03);
}

// One in ten: Huber keeps the window at the accuracy of clean data (~1 cm).
TEST(Robust, TenPercentWrongMatchesStayCentimetreLevel)
{
  SyntheticScene scene = makeFlightScene();
  addPixelNoise(scene, 0.5);
  addWrongMatches(scene, 0.10);
  IncrementalBundleAdjustment ba = fly(scene);
  ba.refine(3);
  EXPECT_LT(worstPoseError(ba, scene), 0.03);
}

TEST(Robust, FindOutliersIsEmptyOnCleanData)
{
  SyntheticScene scene = makeFlightScene();
  addPixelNoise(scene, 0.5); // 0.5 px noise is far below the 2.45 px threshold
  IncrementalBundleAdjustment ba = fly(scene);
  ba.refine(3);
  EXPECT_TRUE(ba.findOutliers().empty());
}

// Every wrong match still in the window must be flagged, and (almost) nothing else.
TEST(Robust, FindOutliersFlagsTheWrongMatches)
{
  SyntheticScene scene = makeFlightScene();
  addPixelNoise(scene, 0.5);
  const auto corrupted = addWrongMatches(scene, 0.05);
  IncrementalBundleAdjustment ba = fly(scene);
  ba.refine(3);

  // The wrong matches whose factor is still in the window.
  std::size_t expected = 0;
  for (const auto & [k, j] : corrupted) expected += (ba.hasPose(k) && ba.hasLandmark(j)) ? 1 : 0;
  ASSERT_GT(expected, 20u);

  std::size_t correct = 0;
  const std::vector<Observation> flagged = ba.findOutliers();
  for (const Observation & o : flagged)
  {
    correct += corrupted.count({o.keyframe, o.landmark});
  }
  EXPECT_GE(correct, expected * 95 / 100) << "flagged " << correct << " of " << expected << " wrong matches";
  EXPECT_LE(flagged.size() - correct, flagged.size() * 5 / 100) << flagged.size() - correct << " false alarms";
}

// ---------------------------------------------------------------- lesson 8.2

namespace
{

  /// Initializes `ba` on keyframes 0 and 1 of `scene` (true poses, landmark guesses 0.3 off).
  void bootstrap(IncrementalBundleAdjustment & ba, const SyntheticScene & scene)
  {
    ba.initialize(keyframeTime(0), scene.true_poses[0], keyframeTime(1), scene.true_poses[1],
                  bootstrapGuesses(scene, 0.3), bootstrapObservations(scene));
  }

  /// Result of a traverse flight.
  struct Traverse
  {
    std::size_t completed{0}; ///< Keyframes processed before the flight ended.
    std::size_t created{0};   ///< Landmarks added after the bootstrap.
  };

  /**
   * @brief Flies the per-keyframe pipeline the VioCore will run (lesson 8.3):
   *
   *   1. split the keyframe's observations into known landmarks / other tracks;
   *   2. addPose() with the known ones (pose guess = last estimate moved by
   *      the true motion, a little off, like the frontend's PnP);
   *   3. the other tracks go to the LandmarkManager, with the optimized pose;
   *   4. addLandmarks() with whatever it hands back.
   *
   * Stops at the first exception (e.g. too few known landmarks) and reports how
   * far it got. `create = false` skips steps 3-4 (bootstrap landmarks only).
   */
  Traverse flyTraverse(IncrementalBundleAdjustment & ba, const SyntheticScene & scene, bool create)
  {
    LandmarkManager manager(scene.K);
    Traverse result;
    bootstrap(ba, scene);
    for (std::size_t k : {std::size_t{0}, std::size_t{1}})
    {
      std::vector<Observation> tracks;
      for (const Observation & o : observationsOf(scene, k))
      {
        if (!ba.hasLandmark(o.landmark)) tracks.push_back(o);
      }
      if (create) result.created += ba.addLandmarks(keyframeTime(k), manager.updateTracks(k, ba.pose(k), tracks));
    }
    result.completed = 2;

    Perturber perturber(17);
    for (std::size_t k = 2; k < scene.true_poses.size(); ++k)
    {
      std::vector<Observation> known, tracks;
      for (const Observation & o : observationsOf(scene, k))
      {
        (ba.hasLandmark(o.landmark) ? known : tracks).push_back(o);
      }
      const gtsam::Pose3 motion = scene.true_poses[k - 1].between(scene.true_poses[k]);
      const gtsam::Pose3 guess = perturber.pose(ba.pose(k - 1) * motion, 0.01, 0.02);
      try
      {
        ba.addPose(k, keyframeTime(k), guess, known);
        if (create) result.created += ba.addLandmarks(keyframeTime(k), manager.updateTracks(k, ba.pose(k), tracks));
      }
      catch (const std::runtime_error &)
      {
        return result;
      }
      result.completed = k + 1;
    }
    return result;
  }

  /// A landmark of the traverse scene seen by keyframes 1 and 2 but not by both bootstrap keyframes.
  std::size_t newTrackOfKeyframes1And2(const SyntheticScene & scene)
  {
    const std::vector<std::size_t> bootstrap = bootstrapLandmarks(scene);
    const std::set<std::size_t> in_graph(bootstrap.begin(), bootstrap.end());
    std::set<std::size_t> seen_by_1;
    for (const Observation & o : observationsOf(scene, 1)) seen_by_1.insert(o.landmark);
    for (const Observation & o : observationsOf(scene, 2))
    {
      if (seen_by_1.count(o.landmark) && !in_graph.count(o.landmark)) return o.landmark;
    }
    throw std::logic_error("test scene has no new track in keyframes 1 and 2");
  }

  /// The NewLandmark the LandmarkManager would produce for `j`: true position, views of keyframes `ks`.
  NewLandmark newLandmark(const SyntheticScene & scene, std::size_t j, const std::vector<std::size_t> & ks)
  {
    NewLandmark landmark{j, scene.true_landmarks[j], {}};
    for (std::size_t k : ks)
    {
      for (const Observation & o : observationsOf(scene, k))
      {
        if (o.landmark == j) landmark.observations.push_back(o);
      }
    }
    return landmark;
  }

  /// Keyframe 2 added with its exact pose and its observations of known landmarks.
  void addPose2(IncrementalBundleAdjustment & ba, const SyntheticScene & scene)
  {
    std::vector<Observation> known;
    for (const Observation & o : observationsOf(scene, 2))
    {
      if (ba.hasLandmark(o.landmark)) known.push_back(o);
    }
    ba.addPose(2, keyframeTime(2), scene.true_poses[2], known);
  }

} // namespace

TEST(AddLandmarks, AddsANewLandmarkWithItsViews)
{
  const SyntheticScene scene = makeTraverseScene();
  IncrementalBundleAdjustment ba(scene.K, 2.0);
  bootstrap(ba, scene);
  addPose2(ba, scene);
  const std::size_t j = newTrackOfKeyframes1And2(scene);
  ASSERT_FALSE(ba.hasLandmark(j));

  EXPECT_EQ(ba.addLandmarks(keyframeTime(2), {newLandmark(scene, j, {1, 2})}), 1u);
  EXPECT_TRUE(ba.hasLandmark(j));
  ba.refine(3);
  EXPECT_LT((ba.landmark(j) - scene.true_landmarks[j]).norm(), 1e-3);
}

TEST(AddLandmarks, SkipsLandmarksAlreadyInTheGraph)
{
  const SyntheticScene scene = makeTraverseScene();
  IncrementalBundleAdjustment ba(scene.K, 2.0);
  bootstrap(ba, scene);
  const std::size_t known = bootstrapLandmarks(scene).front();
  const std::size_t before = ba.numLandmarks();

  // Adding L(known) again would insert a key twice: the smoother would throw.
  EXPECT_EQ(ba.addLandmarks(keyframeTime(1), {newLandmark(scene, known, {0, 1})}), 0u);
  EXPECT_EQ(ba.numLandmarks(), before);
}

// The track's other view is from keyframe 7, which is not in the graph (it
// could be a marginalized one): only 1 usable view, so the point is undetermined.
TEST(AddLandmarks, NeedsTwoViewsInTheWindow)
{
  const SyntheticScene scene = makeTraverseScene();
  IncrementalBundleAdjustment ba(scene.K, 2.0);
  bootstrap(ba, scene);
  addPose2(ba, scene);
  const std::size_t j = newTrackOfKeyframes1And2(scene);

  NewLandmark landmark = newLandmark(scene, j, {2});
  Observation from_outside = landmark.observations.front();
  from_outside.keyframe = 7;
  landmark.observations.push_back(from_outside);

  EXPECT_EQ(ba.addLandmarks(keyframeTime(2), {landmark}), 0u);
  EXPECT_FALSE(ba.hasLandmark(j));
  EXPECT_EQ(ba.addLandmarks(keyframeTime(2), {}), 0u); // nothing to add: no update, no error
}

TEST(Traverse, SceneIsUsable)
{
  // Sanity check of the test scene: every bootstrap landmark is out of view by the end.
  const SyntheticScene scene = makeTraverseScene();
  const std::vector<std::size_t> bootstrap = bootstrapLandmarks(scene);
  const std::set<std::size_t> start(bootstrap.begin(), bootstrap.end());
  for (const Observation & o : observationsOf(scene, 59))
  {
    ASSERT_EQ(start.count(o.landmark), 0u) << "bootstrap landmark " << o.landmark << " still visible";
  }
}

// Without new landmarks, keyframes eventually see too few known points and
// addPose() refuses: the flight ends around keyframe 45 of 60.
TEST(Traverse, BootstrapLandmarksAloneRunOut)
{
  SyntheticScene scene = makeTraverseScene();
  addPixelNoise(scene, 0.5);
  IncrementalBundleAdjustment ba(scene.K, 2.0);
  const Traverse result = flyTraverse(ba, scene, false);
  EXPECT_LT(result.completed, 55u);
  EXPECT_EQ(result.created, 0u);
}

TEST(Traverse, NewLandmarksKeepTheFlightGoing)
{
  const SyntheticScene scene = makeTraverseScene();
  IncrementalBundleAdjustment ba(scene.K, 2.0);
  const Traverse result = flyTraverse(ba, scene, true);

  ASSERT_EQ(result.completed, 60u);
  EXPECT_GT(result.created, 150u);
  EXPECT_GT(ba.numLandmarks(), 100u);
  for (std::size_t k = 0; k < 60; ++k)
  {
    if (!ba.hasPose(k)) continue;
    EXPECT_LT((ba.pose(k).translation() - scene.true_poses[k].translation()).norm(), 0.01) << "keyframe " << k;
  }
}

// With 0.5 px noise the map slowly drifts (monocular VO has no absolute
// reference once the anchors are marginalized), but by less than 1 % of the
// 15 units flown.
TEST(Traverse, DriftStaysBelowOnePercent)
{
  SyntheticScene scene = makeTraverseScene();
  addPixelNoise(scene, 0.5);
  IncrementalBundleAdjustment ba(scene.K, 2.0);
  const Traverse result = flyTraverse(ba, scene, true);

  ASSERT_EQ(result.completed, 60u);
  const double distance = (scene.true_poses[59].translation() - scene.true_poses[0].translation()).norm();
  for (std::size_t k = 0; k < 60; ++k)
  {
    if (!ba.hasPose(k)) continue;
    EXPECT_LT((ba.pose(k).translation() - scene.true_poses[k].translation()).norm(), 0.01 * distance)
      << "keyframe " << k;
  }
}

// ---------------------------------------------------------------- lesson 8.3b

namespace
{

  /// Result of a flight with the outlier gate.
  struct GatedFlight
  {
    double worst_error{-1.0};         ///< Worst pose error in the window [map units]; -1 if it threw.
    std::vector<Observation> removed; ///< Every observation the gate removed.
  };

  /// The 30-keyframe flight, with removeOutliersOf(k) right after each addPose(k).
  GatedFlight flyGated(const SyntheticScene & scene)
  {
    GatedFlight result;
    IncrementalBundleAdjustment ba(scene.K, 2.0);
    ba.initialize(keyframeTime(0), scene.true_poses[0], keyframeTime(1), scene.true_poses[1],
                  bootstrapGuesses(scene, 0.3), bootstrapObservations(scene));
    Perturber perturber(17);
    try
    {
      for (std::size_t k = 2; k < scene.true_poses.size(); ++k)
      {
        ba.addPose(k, keyframeTime(k), perturber.pose(scene.true_poses[k], 0.05, 0.1), observationsOf(scene, k));
        for (const Observation & o : ba.removeOutliersOf(k))
        {
          EXPECT_EQ(o.keyframe, k) << "removeOutliersOf(" << k << ") removed a factor of keyframe " << o.keyframe;
          result.removed.push_back(o);
        }
      }
      ba.refine(3);
      result.worst_error = worstPoseError(ba, scene);
    }
    catch (const std::exception & e)
    {
      ADD_FAILURE() << "flight threw: " << e.what();
    }
    return result;
  }

} // namespace

TEST(Gate, RemovesNothingOnCleanData)
{
  SyntheticScene scene = makeFlightScene();
  addPixelNoise(scene, 0.5);
  const GatedFlight flight = flyGated(scene);
  EXPECT_TRUE(flight.removed.empty()) << flight.removed.size() << " good factors removed";
  EXPECT_LT(flight.worst_error, 0.03);
}

// Removals are (mostly) real wrong matches, and nearly all wrong matches get removed.
// Not 100 %: with this test's rough pose guesses (0.05 rad, ~23 px) and 20 % wrong
// matches, one solver step leaves the new pose slightly unsettled and ~9 % of the
// removals are good measurements. Losing a few good factors costs no accuracy.
TEST(Gate, RemovesMostlyWrongMatches)
{
  SyntheticScene scene = makeFlightScene();
  addPixelNoise(scene, 0.5);
  const auto corrupted = addWrongMatches(scene, 0.20);
  const GatedFlight flight = flyGated(scene);

  std::size_t correct = 0;
  for (const Observation & o : flight.removed)
  {
    correct += corrupted.count({o.keyframe, o.landmark});
  }
  ASSERT_GT(flight.removed.size(), 100u);
  EXPECT_GE(correct, flight.removed.size() * 85 / 100) << flight.removed.size() - correct << " good factors removed";
  // And it catches nearly all of them.
  EXPECT_GE(correct, corrupted.size() * 90 / 100) << "removed " << correct << " of " << corrupted.size();
}

// Huber alone crashes on 1 of these 5 outlier patterns (and drifts to ~2 cm on
// the others); with the gate, all 5 stay near the clean-data accuracy.
TEST(Gate, TwentyPercentWrongMatchesStayAtOneCentimetre)
{
  for (unsigned seed : {99u, 1u, 2u, 3u, 4u})
  {
    SyntheticScene scene = makeFlightScene();
    addPixelNoise(scene, 0.5);
    addWrongMatches(scene, 0.20, seed);
    const GatedFlight flight = flyGated(scene);
    EXPECT_GE(flight.worst_error, 0.0) << "seed " << seed;
    EXPECT_LT(flight.worst_error, 0.015) << "seed " << seed;
  }
}

TEST(Gate, ThirtyPercentWrongMatchesDoNotBreakTheSmoother)
{
  SyntheticScene scene = makeFlightScene();
  addPixelNoise(scene, 0.5);
  addWrongMatches(scene, 0.30);
  const GatedFlight flight = flyGated(scene);
  EXPECT_GE(flight.worst_error, 0.0);
  EXPECT_LT(flight.worst_error, 0.015);
}
