/**
 * @file synthetic_scene.hpp
 * @brief A small synthetic scene with known truth, for testing the backend.
 *
 * @details
 * Cameras move sideways along world x and look along +z with small heading
 * changes, like the start of a monocular VO run (world = first camera, axes
 * x right, y down, z forward). Landmarks fill a box 4-8 units in front.
 * Observations are exact projections; noise and wrong initial guesses are
 * added by the helpers, so every test knows the true answer.
 */
#pragma once

#include <map>
#include <memory>
#include <set>
#include <utility>
#include <random>
#include <vector>

#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/PinholeCamera.h>
#include <gtsam/geometry/Pose3.h>

#include "gtsam_vio/types.hpp"

namespace gtsam_vio::testing
{

  struct SyntheticScene
  {
    gtsam::Cal3_S2::shared_ptr K;
    std::vector<gtsam::Pose3> true_poses;      ///< T_wc.
    std::vector<gtsam::Point3> true_landmarks;
    std::vector<Observation> observations;     ///< Exact pixels inside a 752 x 480 image.
  };

  /// Builds `keyframes` cameras 0.3 units apart and `landmarks` points; seeded, so repeatable.
  inline SyntheticScene makeScene(std::size_t keyframes = 6, std::size_t landmarks = 80,
                                  unsigned seed = 7)
  {
    SyntheticScene scene;
    scene.K = std::make_shared<gtsam::Cal3_S2>(458.0, 458.0, 0.0, 376.0, 240.0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> ux(-2.0, 3.5), uy(-1.2, 1.2), uz(4.0, 8.0);

    for (std::size_t k = 0; k < keyframes; ++k)
    {
      const double heading = 0.03 * std::sin(0.8 * static_cast<double>(k)); // a few degrees
      scene.true_poses.emplace_back(gtsam::Rot3::Ry(heading),
                                    gtsam::Point3(0.3 * static_cast<double>(k), 0.0, 0.0));
    }
    for (std::size_t j = 0; j < landmarks; ++j)
    {
      scene.true_landmarks.emplace_back(ux(rng), uy(rng), uz(rng));
    }
    for (std::size_t k = 0; k < keyframes; ++k)
    {
      const gtsam::PinholeCamera<gtsam::Cal3_S2> camera(scene.true_poses[k], *scene.K);
      for (std::size_t j = 0; j < landmarks; ++j)
      {
        const auto [pixel, in_front] = camera.projectSafe(scene.true_landmarks[j]);
        if (in_front && pixel.x() >= 0 && pixel.x() < 752 && pixel.y() >= 0 && pixel.y() < 480)
        {
          scene.observations.push_back({k, j, pixel});
        }
      }
    }
    return scene;
  }

  /// Keyframe times of the synthetic scenes: 5 keyframes per second [s].
  inline double keyframeTime(std::size_t k) { return 0.2 * static_cast<double>(k); }

  /**
   * @brief A longer flight that keeps the same landmarks in view (lesson 7.4).
   *
   * The camera sways left-right (+-0.8 units), bobs and turns a little, so the
   * landmarks in front stay visible for the whole flight: only the fixed-lag
   * window, not the field of view, decides which variables leave the graph.
   */
  inline SyntheticScene makeFlightScene(std::size_t keyframes = 30, std::size_t landmarks = 120,
                                        unsigned seed = 7)
  {
    SyntheticScene scene;
    scene.K = std::make_shared<gtsam::Cal3_S2>(458.0, 458.0, 0.0, 376.0, 240.0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> ux(-3.0, 3.0), uy(-1.2, 1.2), uz(4.0, 8.0);
    for (std::size_t k = 0; k < keyframes; ++k)
    {
      const double a = 0.35 * static_cast<double>(k);
      scene.true_poses.emplace_back(gtsam::Rot3::Ry(0.04 * std::sin(0.5 * a)),
                                    gtsam::Point3(0.8 * std::sin(a), 0.1 * std::sin(0.7 * a), 0.2 * std::sin(0.3 * a)));
    }
    for (std::size_t j = 0; j < landmarks; ++j)
    {
      scene.true_landmarks.emplace_back(ux(rng), uy(rng), uz(rng));
    }
    for (std::size_t k = 0; k < keyframes; ++k)
    {
      const gtsam::PinholeCamera<gtsam::Cal3_S2> camera(scene.true_poses[k], *scene.K);
      for (std::size_t j = 0; j < landmarks; ++j)
      {
        const auto [pixel, in_front] = camera.projectSafe(scene.true_landmarks[j]);
        if (in_front && pixel.x() >= 0 && pixel.x() < 752 && pixel.y() >= 0 && pixel.y() < 480)
        {
          scene.observations.push_back({k, j, pixel});
        }
      }
    }
    return scene;
  }

  /**
   * @brief A long sideways flight where landmarks leave the image and new ones appear (lesson 8.2).
   *
   * The camera moves 0.25 units per keyframe along x (15 units in 60 keyframes)
   * with small bobbing and turning; landmarks are spread along x over the whole
   * flight plus 5 units on each side (`landmarks` per 60 keyframes). Each
   * keyframe sees a ~10-unit-wide strip, so the bootstrap landmarks are all out
   * of view after ~40 keyframes.
   */
  inline SyntheticScene makeTraverseScene(std::size_t keyframes = 60, std::size_t landmarks = 400,
                                          unsigned seed = 7)
  {
    SyntheticScene scene;
    scene.K = std::make_shared<gtsam::Cal3_S2>(458.0, 458.0, 0.0, 376.0, 240.0);
    std::mt19937 rng(seed);
    const double length = 0.25 * static_cast<double>(keyframes);
    std::uniform_real_distribution<double> ux(-5.0, length + 5.0), uy(-1.2, 1.2), uz(4.0, 8.0);
    landmarks = landmarks * keyframes / 60;
    for (std::size_t k = 0; k < keyframes; ++k)
    {
      const double a = static_cast<double>(k);
      scene.true_poses.emplace_back(gtsam::Rot3::Ry(0.03 * std::sin(0.3 * a)),
                                    gtsam::Point3(0.25 * a, 0.1 * std::sin(0.4 * a), 0.2 * std::sin(0.15 * a)));
    }
    for (std::size_t j = 0; j < landmarks; ++j)
    {
      scene.true_landmarks.emplace_back(ux(rng), uy(rng), uz(rng));
    }
    for (std::size_t k = 0; k < keyframes; ++k)
    {
      const gtsam::PinholeCamera<gtsam::Cal3_S2> camera(scene.true_poses[k], *scene.K);
      for (std::size_t j = 0; j < landmarks; ++j)
      {
        const auto [pixel, in_front] = camera.projectSafe(scene.true_landmarks[j]);
        if (in_front && pixel.x() >= 0 && pixel.x() < 752 && pixel.y() >= 0 && pixel.y() < 480)
        {
          scene.observations.push_back({k, j, pixel});
        }
      }
    }
    return scene;
  }

  /// The observations made by keyframe k.
  inline std::vector<Observation> observationsOf(const SyntheticScene & scene, std::size_t k)
  {
    std::vector<Observation> selected;
    for (const Observation & observation : scene.observations)
    {
      if (observation.keyframe == k) selected.push_back(observation);
    }
    return selected;
  }

  /// Indices of landmarks seen by both keyframe 0 and keyframe 1.
  inline std::vector<std::size_t> bootstrapLandmarks(const SyntheticScene & scene)
  {
    std::vector<bool> in0(scene.true_landmarks.size(), false);
    std::vector<std::size_t> both;
    for (const Observation & o : observationsOf(scene, 0)) in0[o.landmark] = true;
    for (const Observation & o : observationsOf(scene, 1))
    {
      if (in0[o.landmark]) both.push_back(o.landmark);
    }
    return both;
  }

  /// Random perturbations of up to the given size, seeded.
  class Perturber
  {
  public:
    explicit Perturber(unsigned seed) : rng_(seed), unit_(-1.0, 1.0) {}

    gtsam::Vector3 jitter(double size) { return gtsam::Vector3(unit_(rng_), unit_(rng_), unit_(rng_)) * size; }

    gtsam::Pose3 pose(const gtsam::Pose3 & truth, double rotation_rad, double position)
    {
      return gtsam::Pose3(truth.rotation() * gtsam::Rot3::Expmap(jitter(rotation_rad)),
                          truth.translation() + jitter(position));
    }

  private:
    std::mt19937 rng_;
    std::uniform_real_distribution<double> unit_;
  };

  /**
   * @brief Keyframe 1's pose as an imperfect essential-matrix bootstrap would give it.
   *
   * Rotation off by up to `rotation_rad`, baseline direction off by up to
   * `direction_rad`, baseline LENGTH exact (the bootstrap defines the unit of
   * length, so the length is right by definition).
   */
  inline gtsam::Pose3 wrongBootstrapPose(const SyntheticScene & scene, double rotation_rad,
                                         double direction_rad, unsigned seed = 23)
  {
    Perturber perturber(seed);
    const gtsam::Point3 c0 = scene.true_poses[0].translation();
    const gtsam::Point3 baseline = scene.true_poses[1].translation() - c0;
    const gtsam::Rot3 rotation = scene.true_poses[1].rotation() * gtsam::Rot3::Expmap(perturber.jitter(rotation_rad));
    const gtsam::Point3 direction = gtsam::Rot3::Expmap(perturber.jitter(direction_rad)) * baseline;
    return gtsam::Pose3(rotation, c0 + direction.normalized() * baseline.norm());
  }

  /// Bootstrap landmarks with initial guesses up to `size` away from the truth.
  inline std::map<std::size_t, gtsam::Point3> bootstrapGuesses(const SyntheticScene & scene, double size,
                                                               unsigned seed = 11)
  {
    Perturber perturber(seed);
    std::map<std::size_t, gtsam::Point3> guesses;
    for (std::size_t j : bootstrapLandmarks(scene))
    {
      guesses[j] = scene.true_landmarks[j] + perturber.jitter(size);
    }
    return guesses;
  }

  /**
   * @brief Turns a fraction of the observations of keyframes >= 2 into wrong matches.
   *
   * The pixel is moved 20-80 px in a random direction, as when the tracker
   * locks onto a similar-looking corner nearby. Bootstrap observations stay
   * clean (the frontend's essential-matrix RANSAC already filtered them).
   *
   * @return The (keyframe, landmark) pairs that were corrupted.
   */
  inline std::set<std::pair<std::size_t, std::size_t>> addWrongMatches(SyntheticScene & scene, double fraction,
                                                                       unsigned seed = 99)
  {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0), size(20.0, 80.0), angle(0.0, 2.0 * M_PI);
    std::set<std::pair<std::size_t, std::size_t>> corrupted;
    for (Observation & observation : scene.observations)
    {
      if (observation.keyframe < 2 || unit(rng) >= fraction) continue;
      const double length = size(rng), direction = angle(rng);
      observation.pixel += gtsam::Point2(length * std::cos(direction), length * std::sin(direction));
      corrupted.emplace(observation.keyframe, observation.landmark);
    }
    return corrupted;
  }

  /// Adds Gaussian pixel noise with standard deviation `sigma` [px] to every observation.
  inline void addPixelNoise(SyntheticScene & scene, double sigma, unsigned seed = 13)
  {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, sigma);
    for (Observation & observation : scene.observations)
    {
      observation.pixel += gtsam::Point2(noise(rng), noise(rng));
    }
  }

} // namespace gtsam_vio::testing
