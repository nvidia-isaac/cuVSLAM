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

#include "gtest/gtest.h"

#include "camera/observation.h"
#include "common/imu_calibration.h"
#include "common/imu_measurement.h"
#include "imu/imu_preintegration.h"
#include "imu/imu_sba_problem.h"
#include "imu/inertial_optimization.h"

namespace cuvslam::sba_imu {
namespace {

constexpr double kImuRateHz = 200;  // ImuCalibration default
constexpr int64_t kImuPeriodNs = 5'000'000;
constexpr int kSamplesPerInterval = 40;  // 0.2 s between keyframes
constexpr int kNumKeyframes = 20;        // size of the gravity initialization window
constexpr float kAccPrior = 10;          // as the tracking pipelines construct InertialOptimizer
constexpr float kRobustifier = 1e-3f;    // as the tracking pipelines call optimize_inertial

// White-noise densities of the default ImuCalibration
constexpr double kGyroNoiseDensity = 0.00016968;  // rad / (s * sqrt(Hz))
constexpr double kAccNoiseDensity = 0.002;        // m / (s^2 * sqrt(Hz))

Eigen::Matrix3d ExpSO3(const Eigen::Vector3d& rotation_vector) {
  const double angle = rotation_vector.norm();
  if (angle < 1e-12) {
    return Eigen::Matrix3d::Identity();
  }
  return Eigen::AngleAxisd(angle, rotation_vector / angle).toRotationMatrix();
}

Eigen::Vector3d LogSO3(const Eigen::Matrix3d& rotation) {
  const Eigen::AngleAxisd angle_axis(rotation);
  return angle_axis.angle() * angle_axis.axis();
}

double AngleBetween(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  return std::atan2(a.cross(b).norm(), a.dot(b));
}

// Smooth 6-DOF motion of the IMU in the world frame, scaled down to a static rig by scale = 0.
struct Motion {
  double scale = 1;

  Eigen::Matrix3d Rotation(double t) const {
    return ExpSO3(
        scale * Eigen::Vector3d(0.5 * std::sin(1.3 * t), 0.4 * std::sin(0.9 * t + 0.7), 0.6 * std::sin(0.7 * t + 1.9)));
  }
  Eigen::Vector3d Position(double t) const {
    return scale *
           Eigen::Vector3d(0.8 * std::sin(1.1 * t), 0.4 * std::sin(1.7 * t + 0.4), 0.6 * (1 - std::cos(1.3 * t)));
  }
  Eigen::Vector3d Velocity(double t) const {
    return scale * Eigen::Vector3d(0.88 * std::cos(1.1 * t), 0.68 * std::cos(1.7 * t + 0.4), 0.78 * std::sin(1.3 * t));
  }
};

struct Scenario {
  Motion motion;
  // World gravity, tilted by 23 degrees from the default +Y
  Eigen::Vector3d gravity = Eigen::AngleAxisd(0.4, Eigen::Vector3d(1, 0, 0.5).normalized()) *
                            Eigen::Vector3d(0, static_cast<double>(GRAVITY_VALUE), 0);
  Eigen::Vector3d gyro_bias = {0.012, -0.021, 0.017};  // rad/s
  Eigen::Vector3d acc_bias = {0.08, -0.05, 0.11};      // m/s^2
  double imu_noise = 0;                                // multiple of the calibration white noise
  double rotation_noise = 0;                           // rad, on every keyframe rotation from vision
  double position_noise = 0;                           // m, on every keyframe position from vision
  unsigned seed = 7;

  Eigen::Vector3d Velocity(size_t keyframe) const {
    return motion.Velocity(static_cast<double>(keyframe) * kSamplesPerInterval / kImuRateHz);
  }
};

Scenario NoisyScenario() {
  Scenario scenario;
  scenario.imu_noise = 1;
  scenario.rotation_noise = 1e-3;
  scenario.position_noise = 1e-3;
  return scenario;
}

// Keyframe poses as vision gives them, with zero velocities and the preintegration from each keyframe to the next
// integrated with integration_gyro_bias. Each IMU sample is the finite-difference rate over its period, which the
// preintegration integrates back to the true relative rotation and velocity at every sample time.
std::vector<Pose> MakeKeyframes(const Scenario& scenario, const imu::ImuCalibration& calib,
                                const Vector3T& integration_gyro_bias) {
  std::mt19937 rng(scenario.seed);
  std::normal_distribution<double> normal;
  const auto random_vector = [&]() { return Eigen::Vector3d(normal(rng), normal(rng), normal(rng)); };
  const double dt = 1 / kImuRateHz;
  const double gyro_sigma = scenario.imu_noise * kGyroNoiseDensity * std::sqrt(kImuRateHz);
  const double acc_sigma = scenario.imu_noise * kAccNoiseDensity * std::sqrt(kImuRateHz);
  const Motion& motion = scenario.motion;

  std::vector<Pose> poses(kNumKeyframes);
  for (int k = 0; k < kNumKeyframes; k++) {
    const double t = k * kSamplesPerInterval * dt;
    Pose& pose = poses[k];
    pose.w_from_imu.linear() = (motion.Rotation(t) * ExpSO3(scenario.rotation_noise * random_vector())).cast<float>();
    pose.w_from_imu.translation() = (motion.Position(t) + scenario.position_noise * random_vector()).cast<float>();
    pose.preintegration = IMUPreintegration(integration_gyro_bias, Vector3T::Zero());
    if (k + 1 == kNumKeyframes) {
      break;
    }
    for (int n = k * kSamplesPerInterval + 1; n <= (k + 1) * kSamplesPerInterval; n++) {
      const double t0 = (n - 1) * dt;
      const double t1 = n * dt;
      const Eigen::Matrix3d R0 = motion.Rotation(t0);
      const Eigen::Vector3d gyro = LogSO3(R0.transpose() * motion.Rotation(t1)) / dt;
      const Eigen::Vector3d acc =
          R0.transpose() * (motion.Velocity(t1) - motion.Velocity(t0) - scenario.gravity * dt) / dt;
      imu::ImuMeasurement measurement;
      measurement.time_ns = n * kImuPeriodNs;
      measurement.angular_velocity = (gyro + scenario.gyro_bias + gyro_sigma * random_vector()).cast<float>();
      measurement.linear_acceleration = (acc + scenario.acc_bias + acc_sigma * random_vector()).cast<float>();
      pose.preintegration.IntegrateNewMeasurement(calib, measurement);
    }
  }
  return poses;
}

double MaxVelocityError(const std::vector<Pose>& poses, const Scenario& scenario) {
  double max_error = 0;
  for (size_t i = 0; i < poses.size(); i++) {
    const double error = (poses[i].velocity.cast<double>() - scenario.Velocity(i)).norm();
    // std::max would skip a NaN error.
    if (!std::isfinite(error)) {
      return std::numeric_limits<double>::infinity();
    }
    max_error = std::max(max_error, error);
  }
  return max_error;
}

bool AllFinite(const std::vector<Pose>& poses) {
  return std::all_of(poses.begin(), poses.end(), [](const Pose& pose) {
    return pose.velocity.allFinite() && pose.gyro_bias.allFinite() && pose.acc_bias.allFinite();
  });
}

struct Tolerances {
  double gyro_bias;      // rad/s
  double gravity_angle;  // rad
  double acc_bias;       // m/s^2
  double velocity;       // m/s
};

// About ten times the float round-off that remains without noise.
constexpr Tolerances kNoiseFree = {1e-5, 3e-5, 3e-4, 1e-4};
// The noisy bounds hold for 100 noise seeds. The 1 mm of position noise from vision dominates them, because the
// preintegration covariance that weights the velocity and position constraints models IMU noise only.
constexpr double kNoisyGyroBias = 2e-3;
constexpr Tolerances kNoisyLinear = {kNoisyGyroBias, 0.015, 0.15, 0.05};
constexpr Tolerances kNoisyRefinement = {kNoisyGyroBias, 8e-3, 0.075, 0.05};
// The robustified Levenberg-Marquardt step lets acc_prior_info pull the accelerometer bias toward zero on noisy data,
// with gravity tilting by up to |acc_bias| / g to compensate, so the end-to-end bounds are wider.
constexpr Tolerances kNoisyEndToEnd = {3e-3, 0.02, 0.2, 0.05};

}  // namespace

// InertialOptimizer befriends this fixture so that the tests can reach its initialization stages.
class InertialOptimizerTest : public ::testing::Test {
protected:
  static bool EstimateGyroBias(const std::vector<Pose>& poses, Vector3T& gyro_bias) {
    return InertialOptimizer::EstimateGyroBiasFromRotations(poses, gyro_bias);
  }
  bool SolveLinear(std::vector<Pose>& poses, const Vector3T& gyro_bias, Vector3T& gravity, Vector3T& acc_bias) const {
    return optimizer_.SolveVelocitiesGravityAccBias(poses, gyro_bias, gravity, acc_bias);
  }
  bool RefineGravity(std::vector<Pose>& poses, const Vector3T& gyro_bias, Matrix3T& Rgravity,
                     Vector3T& acc_bias) const {
    return optimizer_.RefineGravityDirection(poses, gyro_bias, Rgravity, acc_bias);
  }
  Matrix3T RotationToGravity(const Eigen::Vector3d& gravity) const {
    return optimizer_.RotationToGravity(gravity.cast<float>());
  }
  Eigen::Vector3d GravityOf(const Matrix3T& Rgravity) const {
    return (Rgravity * optimizer_.get_default_gravity()).cast<double>();
  }

  void CheckGyroBiasStage(const Scenario& scenario, double tolerance) const {
    const std::vector<Pose> poses = MakeKeyframes(scenario, calib_, Vector3T::Zero());

    Vector3T gyro_bias = Vector3T::Zero();
    ASSERT_TRUE(EstimateGyroBias(poses, gyro_bias));
    EXPECT_LT((gyro_bias.cast<double>() - scenario.gyro_bias).norm(), tolerance) << gyro_bias.transpose();
  }

  // The stage after the gyroscope bias: the preintegrations are integrated with the true gyroscope bias.
  void CheckLinearStage(const Scenario& scenario, const Tolerances& tolerances) const {
    const Vector3T gyro_bias = scenario.gyro_bias.cast<float>();
    std::vector<Pose> poses = MakeKeyframes(scenario, calib_, gyro_bias);

    Vector3T gravity = Vector3T::Zero();
    Vector3T acc_bias = Vector3T::Zero();
    ASSERT_TRUE(SolveLinear(poses, gyro_bias, gravity, acc_bias));
    EXPECT_LT(AngleBetween(gravity.cast<double>(), scenario.gravity), tolerances.gravity_angle) << gravity.transpose();
    EXPECT_NEAR(gravity.norm(), GRAVITY_VALUE, tolerances.gravity_angle * GRAVITY_VALUE);
    EXPECT_LT((acc_bias.cast<double>() - scenario.acc_bias).norm(), tolerances.acc_bias) << acc_bias.transpose();
    EXPECT_LT(MaxVelocityError(poses, scenario), tolerances.velocity);
  }

  // Starts 6 degrees away from the true gravity direction, with zero velocities and accelerometer bias.
  void CheckRefinementStage(const Scenario& scenario, const Tolerances& tolerances) const {
    const Vector3T gyro_bias = scenario.gyro_bias.cast<float>();
    std::vector<Pose> poses = MakeKeyframes(scenario, calib_, gyro_bias);

    Matrix3T Rgravity = RotationToGravity(ExpSO3(Eigen::Vector3d(0.06, 0, 0.08)) * scenario.gravity);
    Vector3T acc_bias = Vector3T::Zero();
    ASSERT_TRUE(RefineGravity(poses, gyro_bias, Rgravity, acc_bias));
    const Eigen::Vector3d gravity = GravityOf(Rgravity);
    EXPECT_NEAR(gravity.norm(), GRAVITY_VALUE, 1e-4);
    EXPECT_LT(AngleBetween(gravity, scenario.gravity), tolerances.gravity_angle) << gravity.transpose();
    // No rotation about the gravity axis of the default frame
    EXPECT_NEAR(LogSO3(Rgravity.cast<double>()).dot(Eigen::Vector3d::UnitY()), 0, 1e-6);
    EXPECT_LT((acc_bias.cast<double>() - scenario.acc_bias).norm(), tolerances.acc_bias) << acc_bias.transpose();
    EXPECT_LT(MaxVelocityError(poses, scenario), tolerances.velocity);
  }

  void CheckOptimizeInertial(const Scenario& scenario, const Tolerances& tolerances) {
    std::vector<Pose> poses = MakeKeyframes(scenario, calib_, Vector3T::Zero());

    Matrix3T Rgravity = Matrix3T::Identity();
    ASSERT_TRUE(optimizer_.optimize_inertial(poses, calib_, Rgravity, kRobustifier));
    const Eigen::Vector3d gravity = GravityOf(Rgravity);
    EXPECT_NEAR(gravity.norm(), GRAVITY_VALUE, 1e-4);
    EXPECT_LT(AngleBetween(gravity, scenario.gravity), tolerances.gravity_angle) << gravity.transpose();
    for (const Pose& pose : poses) {
      EXPECT_LT((pose.gyro_bias.cast<double>() - scenario.gyro_bias).norm(), tolerances.gyro_bias);
      EXPECT_LT((pose.acc_bias.cast<double>() - scenario.acc_bias).norm(), tolerances.acc_bias);
    }
    EXPECT_LT(MaxVelocityError(poses, scenario), tolerances.velocity);
  }

  const imu::ImuCalibration calib_;
  InertialOptimizer optimizer_{kAccPrior};
};

TEST_F(InertialOptimizerTest, GyroBiasFromRotationsNoiseFree) { CheckGyroBiasStage(Scenario(), kNoiseFree.gyro_bias); }

TEST_F(InertialOptimizerTest, GyroBiasFromRotationsWithNoise) { CheckGyroBiasStage(NoisyScenario(), kNoisyGyroBias); }

TEST_F(InertialOptimizerTest, LinearInitializationNoiseFree) { CheckLinearStage(Scenario(), kNoiseFree); }

TEST_F(InertialOptimizerTest, LinearInitializationWithNoise) { CheckLinearStage(NoisyScenario(), kNoisyLinear); }

TEST_F(InertialOptimizerTest, GravityRefinementNoiseFree) { CheckRefinementStage(Scenario(), kNoiseFree); }

TEST_F(InertialOptimizerTest, GravityRefinementWithNoise) { CheckRefinementStage(NoisyScenario(), kNoisyRefinement); }

TEST_F(InertialOptimizerTest, OptimizeInertialNoiseFree) { CheckOptimizeInertial(Scenario(), kNoiseFree); }

TEST_F(InertialOptimizerTest, OptimizeInertialWithNoise) { CheckOptimizeInertial(NoisyScenario(), kNoisyEndToEnd); }

// A rig that barely moves cannot tell the accelerometer bias from gravity. acc_prior_info keeps every stage well-posed
// and gravity takes up the bias, which tilts it by up to |acc_bias| / g.
TEST_F(InertialOptimizerTest, NearStaticMotionGivesFiniteEstimates) {
  for (double motion_scale : {0.0, 1e-3}) {
    SCOPED_TRACE(motion_scale);
    Scenario scenario = NoisyScenario();
    scenario.motion.scale = motion_scale;
    const double bias_tilt = scenario.acc_bias.norm() / GRAVITY_VALUE;
    std::vector<Pose> poses = MakeKeyframes(scenario, calib_, Vector3T::Zero());

    Vector3T gyro_bias = Vector3T::Zero();
    ASSERT_TRUE(EstimateGyroBias(poses, gyro_bias));
    EXPECT_LT((gyro_bias.cast<double>() - scenario.gyro_bias).norm(), kNoisyGyroBias);
    for (size_t i = 0; i + 1 < poses.size(); i++) {
      poses[i].preintegration.SetNewBias(gyro_bias, Vector3T::Zero());
      poses[i].preintegration.Reintegrate(calib_);
    }

    Vector3T gravity = Vector3T::Zero();
    Vector3T acc_bias = Vector3T::Zero();
    ASSERT_TRUE(SolveLinear(poses, gyro_bias, gravity, acc_bias));
    EXPECT_TRUE(gravity.allFinite() && acc_bias.allFinite() && AllFinite(poses));
    EXPECT_LT(AngleBetween(gravity.cast<double>(), scenario.gravity), 2 * bias_tilt) << gravity.transpose();

    Matrix3T Rgravity = RotationToGravity(gravity.cast<double>());
    ASSERT_TRUE(RefineGravity(poses, gyro_bias, Rgravity, acc_bias));
    EXPECT_TRUE(Rgravity.allFinite() && acc_bias.allFinite() && AllFinite(poses));
    EXPECT_NEAR(GravityOf(Rgravity).norm(), GRAVITY_VALUE, 1e-4);
    EXPECT_LT(AngleBetween(GravityOf(Rgravity), scenario.gravity), 2 * bias_tilt);

    std::vector<Pose> end_to_end = MakeKeyframes(scenario, calib_, Vector3T::Zero());
    Matrix3T end_to_end_Rgravity = Matrix3T::Identity();
    ASSERT_TRUE(optimizer_.optimize_inertial(end_to_end, calib_, end_to_end_Rgravity, kRobustifier));
    EXPECT_TRUE(end_to_end_Rgravity.allFinite() && AllFinite(end_to_end));
    EXPECT_LT(AngleBetween(GravityOf(end_to_end_Rgravity), scenario.gravity), 2 * bias_tilt);
  }
}

TEST_F(InertialOptimizerTest, StagesFailWithoutImuData) {
  std::vector<Pose> poses = MakeKeyframes(Scenario(), calib_, Vector3T::Zero());
  for (Pose& pose : poses) {
    pose.preintegration = IMUPreintegration();
    pose.velocity = Vector3T::Ones();
  }

  Vector3T gyro_bias = Vector3T::Ones();
  EXPECT_FALSE(EstimateGyroBias(poses, gyro_bias));
  EXPECT_EQ(gyro_bias, Vector3T::Ones());

  Vector3T gravity = Vector3T::Ones();
  Vector3T acc_bias = Vector3T::Ones();
  EXPECT_FALSE(SolveLinear(poses, Vector3T::Zero(), gravity, acc_bias));
  Matrix3T Rgravity = Matrix3T::Identity();
  EXPECT_FALSE(RefineGravity(poses, Vector3T::Zero(), Rgravity, acc_bias));
  EXPECT_EQ(gravity, Vector3T::Ones());
  EXPECT_EQ(acc_bias, Vector3T::Ones());
  EXPECT_EQ(Rgravity, Matrix3T::Identity());
  for (const Pose& pose : poses) {
    EXPECT_EQ(pose.velocity, Vector3T::Ones());
  }

  std::vector<Pose> no_poses;
  EXPECT_FALSE(EstimateGyroBias(no_poses, gyro_bias));
  EXPECT_FALSE(SolveLinear(no_poses, Vector3T::Zero(), gravity, acc_bias));
  EXPECT_FALSE(RefineGravity(no_poses, Vector3T::Zero(), Rgravity, acc_bias));
}

// IMU data generated with 70% of the gravity magnitude, as from a badly calibrated accelerometer.
TEST_F(InertialOptimizerTest, LinearInitializationRejectsImplausibleGravity) {
  Scenario scenario;
  scenario.gravity *= 0.7;
  const Vector3T gyro_bias = scenario.gyro_bias.cast<float>();
  std::vector<Pose> poses = MakeKeyframes(scenario, calib_, gyro_bias);

  Vector3T gravity = Vector3T::Zero();
  Vector3T acc_bias = Vector3T::Zero();
  EXPECT_FALSE(SolveLinear(poses, gyro_bias, gravity, acc_bias));
  EXPECT_EQ(gravity, Vector3T::Zero());
  EXPECT_EQ(acc_bias, Vector3T::Zero());
  for (const Pose& pose : poses) {
    EXPECT_EQ(pose.velocity, Vector3T::Zero());
  }
}

// With this many keyframes and this much translation, OptimizeInertialAdaptive takes the gyroscope bias from rotations.
TEST_F(InertialOptimizerTest, OptimizeInertialAdaptiveWithNoise) {
  const Scenario scenario = NoisyScenario();
  std::vector<Pose> poses = MakeKeyframes(scenario, calib_, Vector3T::Zero());
  const std::vector<std::vector<camera::Observation>> no_observations(poses.size());

  Matrix3T Rgravity = Matrix3T::Identity();
  optimizer_.OptimizeInertialAdaptive(poses, calib_, Rgravity, kRobustifier, no_observations, Isometry3T::Identity());
  EXPECT_NEAR(GravityOf(Rgravity).norm(), GRAVITY_VALUE, 1e-4);
  EXPECT_LT(AngleBetween(GravityOf(Rgravity), scenario.gravity), kNoisyEndToEnd.gravity_angle);
  for (const Pose& pose : poses) {
    EXPECT_LT((pose.gyro_bias.cast<double>() - scenario.gyro_bias).norm(), kNoisyEndToEnd.gyro_bias);
  }
}

}  // namespace cuvslam::sba_imu
