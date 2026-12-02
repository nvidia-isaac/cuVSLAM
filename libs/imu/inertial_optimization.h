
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

#pragma once

#include "common/unaligned_types.h"
#include "profiler/profiler.h"
#include "profiler/profiler_enable.h"

#include "camera/observation.h"
#include "imu/imu_sba_problem.h"

namespace cuvslam::sba_imu {

class InertialOptimizer {
public:
  explicit InertialOptimizer(float acc_prior = 1e2) : acc_prior_info(Matrix3T::Identity() * acc_prior) {
    JG << 0, GRAVITY_VALUE, 0, 0, -GRAVITY_VALUE, 0;
  }
  bool optimize_inertial(std::vector<Pose>& poses, const imu::ImuCalibration& calib, Matrix3T& Rgravity,
                         float robustifier = 1e1);

  // Adaptive gyro bias estimation: uses Linear method (rotation residuals) when visual motion
  // is sufficient, falls back to NEC (bearing vector correspondences) for few KFs / static / pure rotation.
  // The rest of the pipeline (linear initialization, gravity refinement, LM) remains the same.
  bool OptimizeInertialAdaptive(std::vector<Pose>& poses, const imu::ImuCalibration& calib, Matrix3T& Rgravity,
                                float robustifier,
                                const std::vector<std::vector<camera::Observation>>& observations_per_kf,
                                const Isometry3T& camera_from_rig);

  [[nodiscard]] const Vector3T& get_default_gravity() const { return default_gravity; }

private:
  friend class InertialOptimizerTest;

  // Gyroscope bias that best aligns the preintegrated rotation of each pair of consecutive poses with their visual
  // relative rotation. Returns false, leaving gyro_bias unchanged, when the poses carry no usable IMU data.
  static bool EstimateGyroBiasFromRotations(const std::vector<Pose>& poses, Vector3T& gyro_bias);

  // Velocities, gravity and accelerometer bias from the preintegrated velocity and position constraints, which are
  // linear in all of them once the gyroscope bias is fixed. Returns false, leaving the outputs and the velocities
  // unchanged, when the system is rank deficient or the gravity magnitude is implausible.
  bool SolveVelocitiesGravityAccBias(std::vector<Pose>& poses, const Vector3T& gyro_bias, Vector3T& gravity,
                                     Vector3T& acc_bias) const;

  // Refines the gravity direction with its magnitude fixed to GRAVITY_VALUE, together with the velocities and the
  // accelerometer bias. Returns false, leaving the outputs and the velocities unchanged, when a linear solve fails.
  bool RefineGravityDirection(std::vector<Pose>& poses, const Vector3T& gyro_bias, Matrix3T& Rgravity,
                              Vector3T& acc_bias) const;

  // Weighted linear least squares behind the two stages above. Gravity is gravity_offset + gravity_basis * y for a
  // 3 x m gravity_basis, and solution = [y, acc_bias, velocity of each pose].
  bool SolveVelocityPositionConstraints(const std::vector<Pose>& poses, const Vector3T& gyro_bias,
                                        const Eigen::Vector3d& gravity_offset, const Eigen::MatrixXd& gravity_basis,
                                        Eigen::VectorXd& solution) const;

  // Rotation from default_gravity's direction to the direction of gravity, about an axis perpendicular to both, so
  // with no rotation about the gravity axis.
  Matrix3T RotationToGravity(const Vector3T& gravity) const;

  float calc_cost_with_update(const std::vector<Pose>& poses, const Matrix3T& Rgravity, const Vector3T& gyro_bias,
                              const Vector3T& acc_bias, const Eigen::VectorXf& updates, float robustifier) const;

  void build_hessian(const std::vector<Pose>& poses, const Matrix3T& Rgravity, const Vector3T& gyro_bias,
                     const Vector3T& acc_bias, float robustifier, Eigen::MatrixXf& hessian, Eigen::VectorXf& rhs) const;

  // Estimate initial gravity direction from average accelerometer readings. Returns Rgravity initial guess.
  static Matrix3T SolveGravityDirection(const std::vector<Pose>& poses, const Vector3T& default_gravity);

  /// World gravity acceleration (m/s²), OpenCV-style world (+Y down) when aligned with an upright camera rig.
  const Vector3T default_gravity = {0, GRAVITY_VALUE, 0};
  Eigen::Matrix<float, 3, 2> JG;
  const Matrix3T acc_prior_info;

  profiler::GravityProfiler::DomainHelper profiler_domain_ = profiler::GravityProfiler::DomainHelper("Gravity");
};

}  // namespace cuvslam::sba_imu
