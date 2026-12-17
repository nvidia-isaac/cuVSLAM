
/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 *
 * NVIDIA software released under the NVIDIA Community License is intended to be used to enable
 * the further development of AI and robotics technologies. Such software has been designed, tested,
 * and optimized for use with NVIDIA hardware, and this License grants permission to use the software
 * solely with such hardware.
 * Subject to the terms of this License, NVIDIA confirms that you are free to commercially use,
 * modify, and distribute the software with NVIDIA hardware. NVIDIA does not claim ownership of any
 * outputs generated using the software or derivative works thereof. Any code contributions that you
 * share with NVIDIA are licensed to NVIDIA as feedback under this License and may be incorporated
 * in future releases without notice or attribution.
 * By using, reproducing, modifying, distributing, performing, or displaying any portion or element
 * of the software or derivative works thereof, you agree to be bound by this License.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "Eigen/Geometry"
#include "gtest/gtest.h"

#include "camera/observation.h"
#include "common/imu_calibration.h"
#include "common/imu_measurement.h"
#include "imu/gyro_bias_nec.h"
#include "imu/imu_preintegration.h"
#include "imu/imu_sba_problem.h"

namespace cuvslam::sba_imu {
namespace {

// The gyro period of the default ImuCalibration, which IMUPreintegration also assumes for the first sample of an
// interval.
constexpr int64_t kImuPeriodNs = 5'000'000;
constexpr double kImuPeriodS = 5e-3;

// One pixel in normalized image coordinates at a 500 px focal length.
constexpr double kPixel = 1.0 / 500.0;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

Eigen::Matrix3d ExpRotation(const Eigen::Vector3d& rotation_vector) {
  const double angle = rotation_vector.norm();
  if (angle == 0.0) {
    return Eigen::Matrix3d::Identity();
  }
  return Eigen::AngleAxisd(angle, rotation_vector / angle).toRotationMatrix();
}

// Angular velocity of the IMU in its own frame. Its direction keeps changing, also within an interval.
Eigen::Vector3d BodyRate(double t) {
  return {0.25 * std::sin(2.0 * t + 0.3), 0.2 * std::cos(1.6 * t), 0.3 * std::sin(2.6 * t + 1.0)};
}

// IMU axes forward-left-up, camera axes right-down-forward, and a small mounting error on top.
Eigen::Matrix3d MakeRbc() {
  Eigen::Matrix3d imu_from_camera;
  imu_from_camera << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  return imu_from_camera * Eigen::AngleAxisd(0.05, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
}

struct SceneOptions {
  Eigen::Vector3d gyro_bias{0.03, -0.02, 0.025};               // added to every gyro sample, rad/s
  Eigen::Vector3d integration_bias = Eigen::Vector3d::Zero();  // bias the preintegrations are computed with
  int num_keyframes = 8;
  int samples_per_interval = 80;  // 0.4 s
  double step_length = 0.25;      // scale of the camera path, m; zero for pure rotation
  double pixel_noise = 0.0;       // standard deviation of the observations, px
  int num_points = 300;
  unsigned seed = 1;
};

struct Scene {
  std::vector<Pose> poses;
  std::vector<std::vector<camera::Observation>> observations_per_kf;
  Eigen::Matrix3d Rbc;
};

// Camera 0 of a rig looks at random points while the IMU turns at BodyRate and the camera moves along a curve, so
// that the direction of travel differs between keyframe pairs. Every third track is also seen by camera 1, with the
// same track id, and the observation lists are shuffled.
Scene MakeScene(const SceneOptions& options) {
  const imu::ImuCalibration calib;
  std::mt19937 rng(options.seed);
  std::normal_distribution<double> standard_normal;
  const double sigma = options.pixel_noise * kPixel;

  Scene scene;
  scene.Rbc = MakeRbc();
  const Eigen::Vector3d camera_in_imu(0.05, -0.03, 0.02);

  // The first camera sits at the world origin and looks along +z.
  std::uniform_real_distribution<double> lateral(-6.0, 6.0);
  std::uniform_real_distribution<double> vertical(-4.5, 4.5);
  std::uniform_real_distribution<double> depth(3.0, 10.0);
  std::vector<Eigen::Vector3d> points;
  for (int p = 0; p < options.num_points; p++) {
    const double x = lateral(rng);
    const double y = vertical(rng);
    points.emplace_back(x, y, depth(rng));
  }

  Eigen::Matrix3d w_from_imu = scene.Rbc.transpose();
  int64_t sample = 0;
  for (int k = 0; k < options.num_keyframes; k++) {
    const Eigen::Vector3d camera_center =
        options.step_length * Eigen::Vector3d(2.0 * std::sin(0.7 * k), std::sin(1.1 * k), 1.5 * std::sin(0.5 * k));
    const Eigen::Matrix3d w_from_camera = w_from_imu * scene.Rbc;

    Pose pose;
    pose.w_from_imu.linear() = w_from_imu.cast<float>();
    pose.w_from_imu.translation() = (camera_center - w_from_imu * camera_in_imu).cast<float>();

    std::vector<camera::Observation> observations;
    for (size_t p = 0; p < points.size(); p++) {
      const Eigen::Vector3d in_camera = w_from_camera.transpose() * (points[p] - camera_center);
      if (in_camera.z() < 1.0) {
        continue;
      }
      const double noise_x = sigma * standard_normal(rng);
      const double noise_y = sigma * standard_normal(rng);
      const Eigen::Vector2d xy = in_camera.head<2>() / in_camera.z() + Eigen::Vector2d(noise_x, noise_y);
      if (std::abs(xy.x()) > 1.0 || std::abs(xy.y()) > 0.8) {
        continue;
      }
      const TrackId track_id = 100 + p;
      observations.emplace_back(CameraId{0}, track_id, xy.cast<float>(), Matrix2T::Identity());
      if (p % 3 == 0) {
        const Eigen::Vector2d xy_in_camera_1 = xy + Eigen::Vector2d(0.2, 0.0);
        observations.emplace_back(CameraId{1}, track_id, xy_in_camera_1.cast<float>(), Matrix2T::Identity());
      }
    }
    std::shuffle(observations.begin(), observations.end(), rng);
    scene.observations_per_kf.push_back(std::move(observations));

    if (k + 1 < options.num_keyframes) {
      pose.preintegration = IMUPreintegration(options.integration_bias.cast<float>(), Vector3T::Zero());
      for (int n = 0; n < options.samples_per_interval; n++) {
        sample++;
        const Eigen::Vector3d rate = BodyRate(static_cast<double>(sample) * kImuPeriodS);
        w_from_imu = w_from_imu * ExpRotation(rate * kImuPeriodS);
        const Vector3T gyro = (rate + options.gyro_bias).cast<float>();
        pose.preintegration.IntegrateNewMeasurement(calib, {sample * kImuPeriodNs, Vector3T::Zero(), gyro});
      }
    }
    scene.poses.push_back(pose);
  }
  return scene;
}

Vector3T Solve(const Scene& scene) { return SolveGyroBiasNec(scene.poses, scene.observations_per_kf, scene.Rbc); }

double BiasError(const Vector3T& estimate, const SceneOptions& options) {
  return (estimate.cast<double>() - options.gyro_bias).norm();
}

// The tolerances of the noisy tests are about twice the largest error over 1000 seeds.
void ExpectBiasRecoveredWithNoise(SceneOptions options, double tolerance) {
  for (unsigned seed = 1; seed <= 5; seed++) {
    options.seed = seed;
    const Vector3T bias = Solve(MakeScene(options));
    EXPECT_LT(BiasError(bias, options), tolerance) << "seed " << seed << ": " << bias.transpose();
  }
}

void ExpectZero(const Vector3T& bias) {
  EXPECT_TRUE(bias.allFinite()) << bias.transpose();
  EXPECT_TRUE(bias.isZero(0.f)) << bias.transpose();
}

camera::Observation MakeObservation(CameraId cam_id, TrackId id, float x, float y) {
  return camera::Observation(cam_id, id, Vector2T(x, y), Matrix2T::Identity());
}

Eigen::Vector3d Bearing(float x, float y) { return Eigen::Vector3d(x, y, 1.0).normalized(); }

}  // namespace

TEST(GyroBiasNec, MatchObservationsPairsCameraZeroTracksById) {
  const std::vector<camera::Observation> obs_i = {MakeObservation(0, 7, 0.1f, -0.2f), MakeObservation(1, 3, 0.5f, 0.5f),
                                                  MakeObservation(0, 3, -0.3f, 0.4f), MakeObservation(0, 9, 0.2f, 0.2f),
                                                  MakeObservation(0, 4, 0.f, 0.f)};
  const std::vector<camera::Observation> obs_j = {
      MakeObservation(0, 3, -0.25f, 0.35f), MakeObservation(1, 9, 0.1f, 0.1f), MakeObservation(0, 7, 0.15f, -0.1f),
      MakeObservation(0, 11, 0.f, 0.f)};
  std::vector<Eigen::Vector3d> bearing_i = {Eigen::Vector3d::UnitX()};
  std::vector<Eigen::Vector3d> bearing_j;

  MatchObservations(obs_i, obs_j, bearing_i, bearing_j);

  // Tracks 7 and 3 are in camera 0 of both keyframes and come in the order of the first keyframe. Track 9 is in
  // camera 1 of the second keyframe, and tracks 4 and 11 are in one keyframe only.
  ASSERT_EQ(bearing_i.size(), 2u);
  ASSERT_EQ(bearing_j.size(), 2u);
  EXPECT_TRUE(bearing_i[0].isApprox(Bearing(0.1f, -0.2f), 1e-12));
  EXPECT_TRUE(bearing_j[0].isApprox(Bearing(0.15f, -0.1f), 1e-12));
  EXPECT_TRUE(bearing_i[1].isApprox(Bearing(-0.3f, 0.4f), 1e-12));
  EXPECT_TRUE(bearing_j[1].isApprox(Bearing(-0.25f, 0.35f), 1e-12));
  for (size_t k = 0; k < 2; k++) {
    EXPECT_NEAR(bearing_i[k].norm(), 1.0, 1e-12);
    EXPECT_NEAR(bearing_j[k].norm(), 1.0, 1e-12);
  }
}

TEST(GyroBiasNec, MatchObservationsSkipsNonFiniteAndRepeatedTracks) {
  const std::vector<camera::Observation> obs_i = {MakeObservation(0, 1, kNaN, 0.f), MakeObservation(0, 2, 0.1f, 0.1f),
                                                  MakeObservation(0, 2, 0.3f, 0.3f), MakeObservation(0, 3, 0.2f, 0.2f)};
  const std::vector<camera::Observation> obs_j = {MakeObservation(0, 1, 0.f, 0.f), MakeObservation(0, 2, 0.1f, 0.2f),
                                                  MakeObservation(0, 3, std::numeric_limits<float>::infinity(), 0.f)};
  std::vector<Eigen::Vector3d> bearing_i;
  std::vector<Eigen::Vector3d> bearing_j;

  MatchObservations(obs_i, obs_j, bearing_i, bearing_j);

  ASSERT_EQ(bearing_i.size(), 1u);
  ASSERT_EQ(bearing_j.size(), 1u);
  EXPECT_TRUE(bearing_i[0].isApprox(Bearing(0.1f, 0.1f), 1e-12));
  EXPECT_TRUE(bearing_j[0].isApprox(Bearing(0.1f, 0.2f), 1e-12));
}

TEST(GyroBiasNec, RecoversBiasWithoutNoise) {
  const SceneOptions options;
  const Vector3T bias = Solve(MakeScene(options));
  EXPECT_LT(BiasError(bias, options), 1e-4) << bias.transpose();
}

TEST(GyroBiasNec, RecoversBiasWithPixelNoise) {
  SceneOptions options;
  options.pixel_noise = 1.0;
  ExpectBiasRecoveredWithNoise(options, 5e-3);
}

TEST(GyroBiasNec, RecoversBiasUnderPureRotation) {
  SceneOptions options;
  options.step_length = 0.0;
  const Vector3T bias = Solve(MakeScene(options));
  EXPECT_LT(BiasError(bias, options), 1e-4) << bias.transpose();
}

TEST(GyroBiasNec, RecoversBiasUnderPureRotationWithPixelNoise) {
  SceneOptions options;
  options.step_length = 0.0;
  options.pixel_noise = 1.0;
  ExpectBiasRecoveredWithNoise(options, 2e-3);
}

// The estimate is the bias itself, not its change from the bias the preintegrations were computed with.
TEST(GyroBiasNec, RecoversBiasFromPreintegrationsWithAnotherBias) {
  SceneOptions options;
  options.integration_bias = Eigen::Vector3d(-0.01, 0.015, 0.005);
  const Vector3T bias = Solve(MakeScene(options));
  EXPECT_LT(BiasError(bias, options), 1e-4) << bias.transpose();
}

TEST(GyroBiasNec, SkipsUnusableKeyframePairs) {
  const SceneOptions options;
  Scene scene = MakeScene(options);
  scene.poses[1].preintegration.dR(0, 0) = kNaN;
  scene.poses[3].preintegration.JRg(2, 1) = kNaN;
  scene.poses[5].preintegration = IMUPreintegration();
  for (size_t k = 0; k < scene.observations_per_kf[2].size(); k += 5) {
    scene.observations_per_kf[2][k].xy.x() = kNaN;
  }

  const Vector3T bias = Solve(scene);
  EXPECT_TRUE(bias.allFinite());
  EXPECT_LT(BiasError(bias, options), 1e-4) << bias.transpose();
}

TEST(GyroBiasNec, ReturnsZeroForASinglePair) {
  SceneOptions options;
  options.num_keyframes = 2;
  ExpectZero(Solve(MakeScene(options)));
}

TEST(GyroBiasNec, ReturnsZeroForTooFewMatches) {
  SceneOptions options;
  options.num_points = 14;
  ExpectZero(Solve(MakeScene(options)));
}

TEST(GyroBiasNec, ReturnsZeroForTooLongIntervals) {
  SceneOptions options;
  options.samples_per_interval = 420;  // 2.1 s
  ExpectZero(Solve(MakeScene(options)));
}

TEST(GyroBiasNec, ReturnsZeroWithoutPreintegrations) {
  Scene scene = MakeScene(SceneOptions());
  for (Pose& pose : scene.poses) {
    pose.preintegration = IMUPreintegration();
  }
  ExpectZero(Solve(scene));
}

TEST(GyroBiasNec, ReturnsZeroForMismatchedObservationLists) {
  Scene scene = MakeScene(SceneOptions());
  scene.observations_per_kf.pop_back();
  ExpectZero(Solve(scene));
}

TEST(GyroBiasNec, ReturnsZeroForNonFiniteInput) {
  {
    Scene scene = MakeScene(SceneOptions());
    scene.Rbc(1, 2) = std::numeric_limits<double>::quiet_NaN();
    ExpectZero(Solve(scene));
  }
  {
    Scene scene = MakeScene(SceneOptions());
    for (std::vector<camera::Observation>& observations : scene.observations_per_kf) {
      for (camera::Observation& observation : observations) {
        observation.xy.y() = kNaN;
      }
    }
    ExpectZero(Solve(scene));
  }
  {
    Scene scene = MakeScene(SceneOptions());
    for (Pose& pose : scene.poses) {
      pose.preintegration.dR(1, 1) = kNaN;
    }
    ExpectZero(Solve(scene));
  }
}

}  // namespace cuvslam::sba_imu
