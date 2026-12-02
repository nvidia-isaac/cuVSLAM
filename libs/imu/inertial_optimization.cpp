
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

#include <cmath>

#include "Eigen/Cholesky"
#include "Eigen/QR"

#include "math/robust_cost_function.h"

#include "common/log.h"
#include "common/rotation_utils.h"
#include "imu/gyro_bias_nec.h"
#include "imu/inertial_optimization.h"

namespace {

using Mat93 = Eigen::Matrix<float, 9, 3>;
using Mat92 = Eigen::Matrix<float, 9, 2>;

using Mat39 = Eigen::Matrix<float, 3, 9>;
using Mat29 = Eigen::Matrix<float, 2, 9>;

struct InertialJacobians {
  Mat92 J_gravity = Mat92::Zero();
  Mat93 J_ba = Mat93::Zero();
  Mat93 J_bg = Mat93::Zero();

  Mat93 J_v1 = Mat93::Zero();
  Mat93 J_v2 = Mat93::Zero();
};

// The linear initialization accepts a gravity magnitude within this fraction of GRAVITY_VALUE. A valid solution misses
// GRAVITY_VALUE by noise plus the part of the accelerometer bias that the motion does not separate from gravity, a few
// tenths of m/s^2 for MEMS IMUs. Gross failures, such as bad visual poses or a camera-IMU time offset, miss it by more.
constexpr float kGravityMagnitudeTolerance = 0.1f;

}  // namespace

namespace cuvslam::sba_imu {

float InertialOptimizer::calc_cost_with_update(const std::vector<Pose>& poses, const Matrix3T& Rgravity,
                                               const Vector3T& gyro_bias, const Vector3T& acc_bias,
                                               const Eigen::VectorXf& updates, float robustifier) const {
  TRACE_EVENT ev = profiler_domain_.trace_event("calc_cost_with_update");

  Matrix3T Rguess;
  Vector3T twist = {updates[0], 0, updates[1]};
  math::Exp(Rguess, twist);

  Vector3T gravity = Rgravity * Rguess * default_gravity;

  Vector3T gyro_guess = gyro_bias + updates.segment<3>(2);
  Vector3T acc_guess = acc_bias + updates.segment<3>(5);

  Vector3T v1, v2;

  float cost = 0;

  Vector9T err;
  Matrix9T info;
  for (size_t i = 0; i < poses.size() - 1; i++) {
    const Pose& pose_left = poses[i];
    const Pose& pose_right = poses[i + 1];

    const auto& preint = pose_left.preintegration;
    const Isometry3T& w_from_imu1 = pose_left.w_from_imu;
    const Isometry3T& w_from_imu2 = pose_right.w_from_imu;

    const Matrix3T dR = preint.GetDeltaRotation(gyro_guess);
    const Vector3T dV = preint.GetDeltaVelocity(gyro_guess, acc_guess);
    const Vector3T dP = preint.GetDeltaPosition(gyro_guess, acc_guess);
    const float dT = preint.GetDeltaT_s();

    v1 = pose_left.velocity + updates.segment<3>(8 + 3 * i);
    v2 = pose_right.velocity + updates.segment<3>(11 + 3 * i);

    const Matrix3T R1T = w_from_imu1.linear().transpose();
    const Matrix3T& R2 = w_from_imu2.linear();

    Vector3T rot_error;
    math::Log(rot_error, dR.transpose() * R1T * R2);

    err.segment<3>(0) = rot_error;
    err.segment<3>(3) = R1T * (v2 - v1 - gravity * dT) - dV;
    err.segment<3>(6) =
        R1T * (w_from_imu2.translation() - w_from_imu1.translation() - v1 * dT - 0.5 * gravity * dT * dT) - dP;

    preint.InfoMatrix(info);

    float squared_err = err.dot(info * err);
    // TODO add robust cost
    cost += math::ComputeHuberLoss(squared_err, robustifier);
  }

  // priors
  cost += acc_guess.dot(acc_prior_info * acc_guess);

  return cost;
}

void InertialOptimizer::build_hessian(const std::vector<Pose>& poses, const Matrix3T& Rgravity,
                                      const Vector3T& gyro_bias, const Vector3T& acc_bias, float robustifier,
                                      Eigen::MatrixXf& hessian, Eigen::VectorXf& rhs) const {
  TRACE_EVENT ev = profiler_domain_.trace_event("build_hessian");
  int num_poses = static_cast<int>(poses.size());
  int num_inertials = num_poses - 1;
  // 3 - for each velocity in each pose, 2 - for gravity, 3 - for gyro bias, 3 - for acc bias
  hessian.setZero();
  rhs.setZero();

  Vector3T rot_error, velocity_error, trans_error;
  Vector3T gravity = Rgravity * default_gravity;

  Vector9T inertial_residual = Vector9T::Zero();
  InertialJacobians inertial_jacobians;

  hessian.block<3, 3>(5, 5) += acc_prior_info;
  rhs.segment<3>(5) += acc_prior_info * acc_bias;

  Vector3T gyro_bias_diff, acc_bias_diff;

  Matrix2T h_rr;
  Eigen::Matrix<float, 2, 3> h_rbg, h_rba, h_rv1, h_rv2;

  Matrix3T h_bgbg, h_bgba, h_bgv1, h_bgv2, h_baba, h_bav1, h_bav2, h_v1v1, h_v1v2, h_v2v2;

  Matrix9T info;
  for (int i = 0; i < num_inertials; i++) {
    const Pose& pose_left = poses[i];
    const Pose& pose_right = poses[i + 1];
    const auto& preint = pose_left.preintegration;
    const Isometry3T& w_from_imu1 = pose_left.w_from_imu;
    const Isometry3T& w_from_imu2 = pose_right.w_from_imu;

    const Matrix3T dR = preint.GetDeltaRotation(gyro_bias);
    const Vector3T dV = preint.GetDeltaVelocity(gyro_bias, acc_bias);
    const Vector3T dP = preint.GetDeltaPosition(gyro_bias, acc_bias);
    const float dT = preint.GetDeltaT_s();
    preint.InfoMatrix(info);

    const Matrix3T R1T = w_from_imu1.linear().transpose();
    const Matrix3T& R2 = w_from_imu2.linear();

    math::Log(rot_error, dR.transpose() * R1T * R2);

    inertial_residual.segment<3>(0) = rot_error;

    inertial_residual.segment<3>(3) = R1T * (pose_right.velocity - pose_left.velocity - gravity * dT) - dV;
    inertial_residual.segment<3>(6) = R1T * (w_from_imu2.translation() - w_from_imu1.translation() -
                                             pose_left.velocity * dT - 0.5 * gravity * dT * dT) -
                                      dP;

    {
      inertial_jacobians.J_gravity.setZero();
      // vel
      inertial_jacobians.J_gravity.block<3, 2>(3, 0) = R1T * Rgravity * JG * dT;
      // tr
      inertial_jacobians.J_gravity.block<3, 2>(6, 0) = 0.5 * R1T * Rgravity * JG * dT * dT;
    }

    {
      gyro_bias_diff = gyro_bias - preint.GetOriginalGyroBias();
      // rot
      inertial_jacobians.J_bg.block<3, 3>(0, 0) = -math::twist_left_inverse_jacobian(rot_error) *
                                                  math::twist_right_jacobian(preint.JRg * gyro_bias_diff) * preint.JRg;
      // vel
      inertial_jacobians.J_bg.block<3, 3>(3, 0) = -preint.JVg;
      // tr
      inertial_jacobians.J_bg.block<3, 3>(6, 0) = -preint.JPg;
    }

    {
      inertial_jacobians.J_ba.setZero();
      // vel
      inertial_jacobians.J_ba.block<3, 3>(3, 0) = -preint.JVa;
      // tr
      inertial_jacobians.J_ba.block<3, 3>(6, 0) = -preint.JPa;
    }
    {
      inertial_jacobians.J_v1.setZero();
      // vel
      inertial_jacobians.J_v1.block<3, 3>(3, 0) = -R1T;
      // tr
      inertial_jacobians.J_v1.block<3, 3>(6, 0) = -R1T * dT;
    }

    {
      inertial_jacobians.J_v2.setZero();
      // vel
      inertial_jacobians.J_v2.block<3, 3>(3, 0) = R1T;
    }

    float squared_err = inertial_residual.dot(info * inertial_residual);
    float w = math::ComputeDHuberLoss(squared_err, robustifier);
    info *= w;

    {
      Mat29 temp = inertial_jacobians.J_gravity.transpose() * info;
      h_rr = temp * inertial_jacobians.J_gravity;
      h_rbg = temp * inertial_jacobians.J_bg;
      h_rba = temp * inertial_jacobians.J_ba;
      h_rv1 = temp * inertial_jacobians.J_v1;
      h_rv2 = temp * inertial_jacobians.J_v2;

      rhs.segment<2>(0) += temp * inertial_residual;
    }

    {
      Mat39 temp = inertial_jacobians.J_bg.transpose() * info;
      h_bgbg = temp * inertial_jacobians.J_bg;
      h_bgba = temp * inertial_jacobians.J_ba;
      h_bgv1 = temp * inertial_jacobians.J_v1;
      h_bgv2 = temp * inertial_jacobians.J_v2;

      rhs.segment<3>(2) += temp * inertial_residual;
    }

    {
      Mat39 temp = inertial_jacobians.J_ba.transpose() * info;
      h_baba = temp * inertial_jacobians.J_ba;
      h_bav1 = temp * inertial_jacobians.J_v1;
      h_bav2 = temp * inertial_jacobians.J_v2;

      rhs.segment<3>(5) += temp * inertial_residual;
    }

    {
      Mat39 temp = inertial_jacobians.J_v1.transpose() * info;
      h_v1v1 = temp * inertial_jacobians.J_v1;
      h_v1v2 = temp * inertial_jacobians.J_v2;

      rhs.segment<3>(8 + 3 * i) += temp * inertial_residual;
    }

    h_v2v2 = inertial_jacobians.J_v2.transpose() * info * inertial_jacobians.J_v2;
    rhs.segment<3>(11 + 3 * i) += inertial_jacobians.J_v2.transpose() * info * inertial_residual;

    hessian.block<2, 2>(0, 0) += h_rr;

    hessian.block<3, 2>(2, 0) += h_rbg.transpose();
    hessian.block<3, 3>(2, 2) += h_bgbg;

    hessian.block<3, 2>(5, 0) += h_rba.transpose();
    hessian.block<3, 3>(5, 2) += h_bgba.transpose();
    hessian.block<3, 3>(5, 5) += h_baba;

    hessian.block<3, 2>(8 + 3 * i, 0) += h_rv1.transpose();
    hessian.block<3, 3>(8 + 3 * i, 2) += h_bgv1.transpose();
    hessian.block<3, 3>(8 + 3 * i, 5) += h_bav1.transpose();
    hessian.block<3, 3>(8 + 3 * i, 8 + 3 * i) += h_v1v1;

    hessian.block<3, 2>(11 + 3 * i, 0) += h_rv2.transpose();
    hessian.block<3, 3>(11 + 3 * i, 2) += h_bgv2.transpose();
    hessian.block<3, 3>(11 + 3 * i, 5) += h_bav2.transpose();
    hessian.block<3, 3>(11 + 3 * i, 8 + 3 * i) += h_v1v2.transpose();
    hessian.block<3, 3>(11 + 3 * i, 11 + 3 * i) += h_v2v2;
  }
}

Matrix3T InertialOptimizer::SolveGravityDirection(const std::vector<Pose>& poses, const Vector3T& default_gravity) {
  // Average all accelerometer measurements across all preintegrations, expressed
  // in world frame. When static: acc_world ≈ -gravity_world (reaction force).
  Vector3T avg_acc_world = Vector3T::Zero();
  int count = 0;
  for (size_t i = 0; i + 1 < poses.size(); i++) {
    const Matrix3T& R_world = poses[i].w_from_imu.linear();
    for (const auto& m : poses[i].preintegration.measurements()) {
      avg_acc_world += R_world * m.linear_acceleration;
      count++;
    }
  }
  if (count == 0) {
    return Matrix3T::Identity();
  }
  avg_acc_world /= count;

  // Gravity direction in world frame: opposite of measured acc
  Vector3T gravity_dir = -avg_acc_world;

  // Rgravity: minimal rotation from default_gravity direction to estimated gravity direction.
  // FromTwoVectors naturally produces zero rotation around the gravity axis (no yaw bias).
  Eigen::Quaternionf q = Eigen::Quaternionf::FromTwoVectors(default_gravity.normalized(), gravity_dir.normalized());
  return q.toRotationMatrix();
}

Matrix3T InertialOptimizer::RotationToGravity(const Vector3T& gravity) const {
  return Eigen::Quaternionf::FromTwoVectors(default_gravity, gravity).toRotationMatrix();
}

// Gyroscope bias from rotations (Qin et al., T-RO 2018, Sec. V-B.1, eq. (15)): Gauss-Newton on the residual r_dR of
// Forster et al., T-RO 2017, eq. (45) between the visual relative rotation R_i^T R_{i+1} and the preintegrated rotation
// corrected to first order in the bias (eq. (44)), with the bias Jacobian of eq. (81). Its first step with small-angle
// Jacobians is the linear solve of eq. (15).
bool InertialOptimizer::EstimateGyroBiasFromRotations(const std::vector<Pose>& poses, Vector3T& gyro_bias) {
  constexpr int kMaxIterations = 5;
  constexpr double kConvergedStep = 1e-6;  // rad/s

  Eigen::Vector3d bias = Eigen::Vector3d::Zero();
  for (int iteration = 0; iteration < kMaxIterations; iteration++) {
    const Vector3T current_bias = bias.cast<float>();
    Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
    Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
    for (size_t i = 0; i + 1 < poses.size(); i++) {
      const IMUPreintegration& preint = poses[i].preintegration;
      if (preint.empty()) {
        continue;
      }
      const Matrix3T visual_rotation = poses[i].w_from_imu.linear().transpose() * poses[i + 1].w_from_imu.linear();
      Vector3T residual;
      math::Log(residual, preint.GetDeltaRotation(current_bias).transpose() * visual_rotation);
      const Vector3T bias_correction = preint.JRg * (current_bias - preint.GetOriginalGyroBias());
      const Matrix3T jacobian =
          -math::twist_left_inverse_jacobian(residual) * math::twist_right_jacobian(bias_correction) * preint.JRg;
      normal += (jacobian.transpose() * jacobian).cast<double>();
      gradient += (jacobian.transpose() * residual).cast<double>();
    }
    const Eigen::LLT<Eigen::Matrix3d> decomposition(normal);
    if (decomposition.info() != Eigen::Success) {
      return false;
    }
    const Eigen::Vector3d step = -decomposition.solve(gradient);
    bias += step;
    if (step.norm() < kConvergedStep) {
      break;
    }
  }
  if (!bias.allFinite()) {
    return false;
  }
  gyro_bias = bias.cast<float>();
  return true;
}

// Velocity and position rows of the residual of Forster et al. eq. (45) for consecutive poses i and j = i + 1, with the
// rotations fixed and the accelerometer bias update of eq. (44) around the bias b_a0 the deltas were integrated with:
//   r_dv = R_i^T (v_j - v_i - g dt) - (dV + JVa (b_a - b_a0))
//   r_dp = R_i^T (p_j - p_i - v_i dt - g dt^2 / 2) - (dP + JPa (b_a - b_a0))
// They are linear in the velocities, gravity and b_a (Qin et al. eqs. (17)-(19) with scale 1). Whitening each pair by
// its preintegrated velocity and position covariance (Forster et al. Sec. VI-B, without the rotation noise since the
// rotations come from vision) puts acc_prior_info, the zero-mean bias prior of the LM cost, on the same scale.
bool InertialOptimizer::SolveVelocityPositionConstraints(const std::vector<Pose>& poses, const Vector3T& gyro_bias,
                                                         const Eigen::Vector3d& gravity_offset,
                                                         const Eigen::MatrixXd& gravity_basis,
                                                         Eigen::VectorXd& solution) const {
  using Matrix63d = Eigen::Matrix<double, 6, 3>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;

  const auto num_poses = static_cast<Eigen::Index>(poses.size());
  if (num_poses < 2) {
    return false;
  }
  const Eigen::Index acc_bias_col = gravity_basis.cols();
  const Eigen::Index velocity_col = acc_bias_col + 3;
  const Eigen::Index num_unknowns = velocity_col + 3 * num_poses;

  Eigen::MatrixXd system = Eigen::MatrixXd::Zero(6 * (num_poses - 1) + 3, num_unknowns);
  Eigen::VectorXd target = Eigen::VectorXd::Zero(system.rows());
  Eigen::Index row = 0;
  for (Eigen::Index i = 0; i + 1 < num_poses; i++) {
    const Pose& pose_i = poses[i];
    const Pose& pose_j = poses[i + 1];
    const IMUPreintegration& preint = pose_i.preintegration;
    if (preint.empty()) {
      continue;
    }
    const Eigen::LLT<Matrix6d> covariance(preint.cov_matrix_.block<6, 6>(3, 3).cast<double>());
    if (covariance.info() != Eigen::Success) {
      continue;
    }

    const double dt = preint.GetDeltaT_s();
    const Eigen::Matrix3d Rt = pose_i.w_from_imu.linear().transpose().cast<double>();
    const Eigen::Vector3d dp = (pose_j.w_from_imu.translation() - pose_i.w_from_imu.translation()).cast<double>();
    const Vector3T& acc_bias_0 = preint.GetOriginalAccBias();

    Matrix63d d_velocity_i, d_velocity_j, d_gravity, d_acc_bias;
    d_velocity_i << -Rt, -dt * Rt;
    d_velocity_j << Rt, Eigen::Matrix3d::Zero();
    d_gravity << -dt * Rt, -0.5 * dt * dt * Rt;
    d_acc_bias << -preint.JVa.cast<double>(), -preint.JPa.cast<double>();
    Vector6d pair_target;
    pair_target << (preint.GetDeltaVelocity(gyro_bias, acc_bias_0) - preint.JVa * acc_bias_0).cast<double>(),
        (preint.GetDeltaPosition(gyro_bias, acc_bias_0) - preint.JPa * acc_bias_0).cast<double>() - Rt * dp;
    pair_target -= d_gravity * gravity_offset;

    Eigen::Matrix<double, 6, Eigen::Dynamic> pair_rows =
        Eigen::Matrix<double, 6, Eigen::Dynamic>::Zero(6, num_unknowns);
    pair_rows.leftCols(acc_bias_col) = d_gravity * gravity_basis;
    pair_rows.middleCols<3>(acc_bias_col) = d_acc_bias;
    pair_rows.middleCols<3>(velocity_col + 3 * i) = d_velocity_i;
    pair_rows.middleCols<3>(velocity_col + 3 * (i + 1)) = d_velocity_j;

    // With covariance = L L^T, |L^-1 (pair_rows x - pair_target)|^2 is the Mahalanobis norm of the residual.
    system.middleRows<6>(row) = covariance.matrixL().solve(pair_rows);
    target.segment<6>(row) = covariance.matrixL().solve(pair_target);
    row += 6;
  }

  const Eigen::Index prior_row = row;
  const Eigen::LLT<Eigen::Matrix3d> prior(acc_prior_info.cast<double>());
  const bool has_prior = prior.info() == Eigen::Success;
  if (has_prior) {
    system.block<3, 3>(prior_row, acc_bias_col) = Eigen::Matrix3d(prior.matrixU());
    row += 3;
  }

  if (row < num_unknowns) {
    return false;
  }
  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> decomposition(system.topRows(row));
  if (decomposition.rank() < num_unknowns) {
    return false;
  }
  solution = decomposition.solve(target.head(row));

  // The preintegration covariance models IMU noise only, but the constraints also carry the noise of the visual poses.
  // Scaling the covariance by the a-posteriori variance factor of the fit, when it exceeds 1, keeps acc_prior_info in
  // proportion to the data where the motion does not separate b_a from gravity. It leaves the data-only solution as is.
  if (has_prior && row > num_unknowns) {
    const double variance_factor =
        (system.topRows(row) * solution - target.head(row)).squaredNorm() / static_cast<double>(row - num_unknowns);
    if (variance_factor > 1) {
      system.block<3, 3>(prior_row, acc_bias_col) *= std::sqrt(variance_factor);
      decomposition.compute(system.topRows(row));
      solution = decomposition.solve(target.head(row));
    }
  }
  return solution.allFinite();
}

// Linear initialization (Qin et al. Sec. V-B.2, eqs. (16)-(20)) with the scale known, so X = [g, b_a, v_0..v_n-1].
// Unlike the paper, this step solves for b_a too; acc_prior_info holds it where the motion cannot tell it from gravity.
bool InertialOptimizer::SolveVelocitiesGravityAccBias(std::vector<Pose>& poses, const Vector3T& gyro_bias,
                                                      Vector3T& gravity, Vector3T& acc_bias) const {
  Eigen::VectorXd solution;
  if (!SolveVelocityPositionConstraints(poses, gyro_bias, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(3, 3),
                                        solution)) {
    TraceDebug("Linear IMU initialization: the velocity and position constraints are rank deficient");
    return false;
  }
  const Vector3T solved_gravity = solution.head<3>().cast<float>();
  if (std::abs(solved_gravity.norm() - GRAVITY_VALUE) > kGravityMagnitudeTolerance * GRAVITY_VALUE) {
    TraceDebug("Linear IMU initialization: implausible gravity magnitude %f", solved_gravity.norm());
    return false;
  }
  gravity = solved_gravity;
  acc_bias = solution.segment<3>(3).cast<float>();
  for (size_t i = 0; i < poses.size(); i++) {
    poses[i].velocity = solution.segment<3>(6 + 3 * static_cast<Eigen::Index>(i)).cast<float>();
  }
  return true;
}

// Gravity refinement (Qin et al. Sec. V-B.3, Fig. 5): with |g| = GRAVITY_VALUE, solve again for the velocities, b_a and
// a perturbation in the tangent plane of the gravity direction, a few times. The tangent basis is the LM's gravity
// perturbation Rgravity * Exp([theta_x, 0, theta_z]) * default_gravity, whose derivative is -Rgravity * JG, and the
// exponential map moves the direction (Forster et al. Sec. III-C) instead of renormalizing.
bool InertialOptimizer::RefineGravityDirection(std::vector<Pose>& poses, const Vector3T& gyro_bias, Matrix3T& Rgravity,
                                               Vector3T& acc_bias) const {
  constexpr int kMaxIterations = 5;
  constexpr float kConvergedAngle = 1e-6f;  // rad

  Matrix3T rotation = Rgravity;
  Eigen::VectorXd solution;
  for (int iteration = 0; iteration < kMaxIterations; iteration++) {
    const Eigen::Vector3d gravity = (rotation * default_gravity).cast<double>();
    const Eigen::MatrixXd tangent_basis = (-rotation * JG).cast<double>();
    if (!SolveVelocityPositionConstraints(poses, gyro_bias, gravity, tangent_basis, solution)) {
      TraceDebug("Gravity refinement: the velocity and position constraints are rank deficient");
      return false;
    }
    const Vector3T twist(static_cast<float>(solution[0]), 0.f, static_cast<float>(solution[1]));
    Matrix3T perturbation;
    math::Exp(perturbation, twist);
    // Rgravity must not rotate about the gravity axis, which rotation * perturbation can.
    rotation = RotationToGravity(rotation * perturbation * default_gravity);
    if (twist.norm() < kConvergedAngle) {
      break;
    }
  }
  Rgravity = rotation;
  acc_bias = solution.segment<3>(2).cast<float>();
  for (size_t i = 0; i < poses.size(); i++) {
    poses[i].velocity = solution.segment<3>(5 + 3 * static_cast<Eigen::Index>(i)).cast<float>();
  }
  return true;
}

bool InertialOptimizer::optimize_inertial(std::vector<Pose>& poses, const imu::ImuCalibration& calib,
                                          Matrix3T& Rgravity, float robustifier) {
  TRACE_EVENT ev = profiler_domain_.trace_event("optimize_inertial");

  if (poses.size() < 2) {
    return false;
  }
  int num_poses = static_cast<int>(poses.size());

  Vector3T gyro_bias = Vector3T::Zero();
  if (!EstimateGyroBiasFromRotations(poses, gyro_bias)) {
    TraceDebug("Gyro bias from rotations failed, keeping zero gyro bias");
  }
  for (Pose& p : poses) {
    p.gyro_bias = gyro_bias;
  }
  for (size_t i = 0; i + 1 < poses.size(); i++) {
    poses[i].preintegration.SetNewBias(gyro_bias, Vector3T::Zero());
  }

  // Reintegrate with the new gyro bias for accurate position and velocity deltas
  for (size_t i = 0; i + 1 < poses.size(); i++) {
    poses[i].preintegration.Reintegrate(calib);
  }

  Vector3T acc_bias = Vector3T::Zero();
  Vector3T linear_gravity;
  if (SolveVelocitiesGravityAccBias(poses, gyro_bias, linear_gravity, acc_bias)) {
    Rgravity = RotationToGravity(linear_gravity);
  } else {
    TraceDebug("Linear IMU initialization failed, falling back to average-acc gravity estimate");
    Rgravity = SolveGravityDirection(poses, default_gravity);
  }
  if (!RefineGravityDirection(poses, gyro_bias, Rgravity, acc_bias)) {
    TraceDebug("Gravity refinement failed, keeping the unrefined gravity estimate");
  }

  Eigen::MatrixXf hessian;
  // 3 - for each velocity in each pose, 2 - for gravity, 3 - for gyro bias, 3 - for acc bias
  hessian.setZero(3 * num_poses + 8, 3 * num_poses + 8);

  Eigen::VectorXf negative_gradient;
  negative_gradient.setZero(3 * num_poses + 8);

  auto initial_cost = calc_cost_with_update(poses, Rgravity, gyro_bias, acc_bias, negative_gradient, robustifier);
  if (initial_cost < 1e-5) {
    for (Pose& p : poses) {
      p.gyro_bias = gyro_bias;
      p.acc_bias = acc_bias;
    }
    return true;
  }
  auto current_cost = initial_cost;

  build_hessian(poses, Rgravity, gyro_bias, acc_bias, robustifier, hessian, negative_gradient);

  Eigen::VectorXf scaling = hessian.diagonal();

  float lambda = 1.f;

  int32_t num_iterations = 0;

  const int max_iterations = 15;
  do {
    ++num_iterations;
    Eigen::MatrixXf augmented_system = hessian + (lambda * scaling).asDiagonal().toDenseMatrix();

    TRACE_EVENT ev2 = profiler_domain_.trace_event("solve");
    Eigen::LDLT<Eigen::MatrixXf, Eigen::Lower> decomposition(augmented_system);
    Eigen::VectorXf step = decomposition.solve(-negative_gradient);
    ev2.Pop();

    auto cost = calc_cost_with_update(poses, Rgravity, gyro_bias, acc_bias, step, robustifier);
    auto predicted_relative_reduction =
        step.dot(hessian * step) / current_cost + 2.f * lambda * step.dot(scaling.asDiagonal() * step) / current_cost;

    if ((predicted_relative_reduction < sqrt_epsilon()) && (step.template lpNorm<1>() < sqrt_epsilon())) {
      current_cost = cost;

      for (Pose& p : poses) {
        p.gyro_bias = gyro_bias;
        p.acc_bias = acc_bias;
      }
      break;
    }

    auto rho = (1.f - cost / current_cost) / predicted_relative_reduction;

    // we have achieved sufficient decrease
    if (rho > 0.25f) {
      // accept step

      {
        TRACE_EVENT ev1 = profiler_domain_.trace_event("update");
        Matrix3T R;
        Vector3T twist = {step[0], 0, step[1]};
        math::Exp(R, twist);
        Rgravity = Rgravity * R;

        gyro_bias += step.segment<3>(2);
        acc_bias += step.segment<3>(5);

        {
          TRACE_EVENT ev2 = profiler_domain_.trace_event("update velocity");
          for (int id = 0; id < num_poses; id++) {
            Pose& p = poses[id];
            p.velocity += step.segment<3>(8 + 3 * id);
          }
        }

        TRACE_EVENT ev2 = profiler_domain_.trace_event("set new bias");
        for (int id = 0; id < num_poses - 1; id++) {
          Pose& p = poses[id];
          p.preintegration.SetNewBias(gyro_bias, acc_bias);
        }
      }

      // our model is good
      if (rho > 0.75f) {
        if (lambda * 0.125f > 0.f) {
          lambda *= 0.5f;
        }
      }

      current_cost = cost;

      build_hessian(poses, Rgravity, gyro_bias, acc_bias, robustifier, hessian, negative_gradient);

      scaling = scaling.cwiseMax(hessian.diagonal());
    } else {
      lambda *= 5.f;
    }
  } while (num_iterations < max_iterations);

  // Always commit the best available biases: LM result if it improved, otherwise
  // the linear initialization and gravity refinement estimates, which are already valid.
  if (current_cost >= initial_cost) {
    TraceDebug("LM did not improve cost (%.4f >= %.4f), keeping linear/refine estimate", current_cost, initial_cost);
  }
  for (Pose& p : poses) {
    p.gyro_bias = gyro_bias;
    p.acc_bias = acc_bias;
  }

  return true;
}

bool InertialOptimizer::OptimizeInertialAdaptive(
    std::vector<Pose>& poses, const imu::ImuCalibration& calib, Matrix3T& Rgravity, float robustifier,
    const std::vector<std::vector<camera::Observation>>& observations_per_kf, const Isometry3T& camera_from_rig) {
  TRACE_EVENT ev = profiler_domain_.trace_event("OptimizeInertialAdaptive");

  if (poses.size() < 2) {
    return false;
  }
  int num_poses = static_cast<int>(poses.size());

  // Rbc = R_imu_from_camera = rig_from_imu^{-1} * camera_from_rig^{-1}
  const Eigen::Matrix3d Rbc =
      (calib.rig_from_imu().linear().transpose() * camera_from_rig.linear().transpose()).cast<double>();

  // Adaptive gyro bias estimation: Linear (accurate) when visual motion is sufficient,
  // NEC (robust) when KFs are few or motion is degenerate (static / pure rotation).
  constexpr size_t kMinPosesForLinear = 8;
  constexpr float kMinTranslation = 0.01f;

  float avg_translation = 0;
  for (size_t i = 0; i + 1 < poses.size(); i++) {
    avg_translation += (poses[i + 1].w_from_imu.translation() - poses[i].w_from_imu.translation()).norm();
  }
  avg_translation /= std::max<size_t>(poses.size() - 1, 1);

  Vector3T gyro_bias;
  if (poses.size() >= kMinPosesForLinear && avg_translation >= kMinTranslation) {
    // Sufficient visual motion → Linear method (more accurate)
    TraceMessage("IMU init: Linear method (poses=%zu, avg_trans=%.4f)\n", poses.size(), avg_translation);
    gyro_bias = Vector3T::Zero();
    if (!EstimateGyroBiasFromRotations(poses, gyro_bias)) {
      TraceDebug("Gyro bias from rotations failed, keeping zero gyro bias");
    }
  } else {
    // Few KFs / static / pure rotation → NEC method (bearing vectors only)
    TraceMessage("IMU init: NEC method (poses=%zu, avg_trans=%.4f)\n", poses.size(), avg_translation);
    gyro_bias = SolveGyroBiasNec(poses, observations_per_kf, Rbc);
  }
  // Update poses with new gyro bias
  for (size_t i = 0; i + 1 < poses.size(); i++) {
    poses[i].gyro_bias = gyro_bias;
    poses[i].preintegration.SetNewBias(gyro_bias, Vector3T::Zero());
  }
  if (!poses.empty()) {
    poses.back().gyro_bias = gyro_bias;
  }

  // Reintegrate with new gyro bias for accurate dP/dV
  for (size_t i = 0; i + 1 < poses.size(); i++) {
    poses[i].preintegration.Reintegrate(calib);
  }

  // Linear initialization -> gravity refinement -> LM optimization
  Vector3T acc_bias = Vector3T::Zero();
  Vector3T linear_gravity;
  if (SolveVelocitiesGravityAccBias(poses, gyro_bias, linear_gravity, acc_bias)) {
    Rgravity = RotationToGravity(linear_gravity);
  } else {
    TraceDebug("Linear IMU initialization failed, falling back to average-acc gravity estimate");
    Rgravity = SolveGravityDirection(poses, default_gravity);
  }
  if (!RefineGravityDirection(poses, gyro_bias, Rgravity, acc_bias)) {
    TraceDebug("Gravity refinement failed, keeping the unrefined gravity estimate");
  }

  Eigen::MatrixXf hessian;
  hessian.setZero(3 * num_poses + 8, 3 * num_poses + 8);

  Eigen::VectorXf negative_gradient;
  negative_gradient.setZero(3 * num_poses + 8);

  auto initial_cost = calc_cost_with_update(poses, Rgravity, gyro_bias, acc_bias, negative_gradient, robustifier);
  if (initial_cost < 1e-5) {
    return true;
  }
  auto current_cost = initial_cost;

  build_hessian(poses, Rgravity, gyro_bias, acc_bias, robustifier, hessian, negative_gradient);

  Eigen::VectorXf scaling = hessian.diagonal();
  float lambda = 1.f;
  int32_t num_iterations = 0;
  const int max_iterations = 8;

  do {
    ++num_iterations;
    Eigen::MatrixXf augmented_system = hessian + (lambda * scaling).asDiagonal().toDenseMatrix();

    TRACE_EVENT ev2 = profiler_domain_.trace_event("solve");
    Eigen::LDLT<Eigen::MatrixXf, Eigen::Lower> decomposition(augmented_system);
    Eigen::VectorXf step = decomposition.solve(-negative_gradient);
    ev2.Pop();

    auto cost = calc_cost_with_update(poses, Rgravity, gyro_bias, acc_bias, step, robustifier);
    auto predicted_relative_reduction =
        step.dot(hessian * step) / current_cost + 2.f * lambda * step.dot(scaling.asDiagonal() * step) / current_cost;

    if ((predicted_relative_reduction < sqrt_epsilon()) && (step.template lpNorm<1>() < sqrt_epsilon())) {
      current_cost = cost;
      for (Pose& p : poses) {
        p.gyro_bias = gyro_bias;
        p.acc_bias = acc_bias;
      }
      break;
    }

    auto rho = (1.f - cost / current_cost) / predicted_relative_reduction;

    if (rho > 0.25f) {
      {
        TRACE_EVENT ev1 = profiler_domain_.trace_event("update");
        Matrix3T R;
        Vector3T twist = {step[0], 0, step[1]};
        math::Exp(R, twist);
        Rgravity = Rgravity * R;

        gyro_bias += step.segment<3>(2);
        acc_bias += step.segment<3>(5);

        for (int id = 0; id < num_poses; id++) {
          poses[id].velocity += step.segment<3>(8 + 3 * id);
        }

        for (int id = 0; id < num_poses - 1; id++) {
          poses[id].preintegration.SetNewBias(gyro_bias, acc_bias);
        }
      }

      if (rho > 0.75f) {
        if (lambda * 0.125f > 0.f) {
          lambda *= 0.5f;
        }
      }

      current_cost = cost;
      build_hessian(poses, Rgravity, gyro_bias, acc_bias, robustifier, hessian, negative_gradient);
      scaling = scaling.cwiseMax(hessian.diagonal());
    } else {
      lambda *= 5.f;
    }
  } while (num_iterations < max_iterations);

  if (current_cost < initial_cost) {
    for (Pose& p : poses) {
      p.gyro_bias = gyro_bias;
      p.acc_bias = acc_bias;
    }
  }

  // After joint optimization: reintegrate with refined gyro bias, then refine KF poses.
  // Replace visual rotation with IMU-propagated rotation and estimate translation direction
  // from epipolar geometry with known R. Similar to Stereo-NEC's EstimateTranslation.
  for (size_t i = 0; i + 1 < poses.size(); i++) {
    poses[i].preintegration.SetNewBias(gyro_bias, acc_bias);
    poses[i].preintegration.Reintegrate(calib);
  }
  {
    // Step 1: IMU rotation propagation (anchor first frame, propagate rest)
    for (size_t i = 0; i + 1 < poses.size(); i++) {
      Matrix3T dR = poses[i].preintegration.GetDeltaRotation(gyro_bias);
      poses[i + 1].w_from_imu.linear() = common::CalculateRotationFromSVD<float, 3>(poses[i].w_from_imu.linear() * dR);
    }

    // Step 2: Translation estimation with known rotation
    // camera_from_rig transforms IMU-frame rotation to camera-frame for epipolar geometry
    Matrix3T rig_from_cam = camera_from_rig.inverse().linear();
    for (size_t i = 0; i + 1 < poses.size(); i++) {
      // Relative rotation in camera frame
      Matrix3T R_ij_imu = poses[i].w_from_imu.linear().transpose() * poses[i + 1].w_from_imu.linear();
      Eigen::Matrix3d R_cam = (camera_from_rig.linear() * R_ij_imu * rig_from_cam).cast<double>();

      // Match bearing vectors between consecutive KFs
      std::vector<Eigen::Vector3d> bearing_i, bearing_j;
      MatchObservations(observations_per_kf[i], observations_per_kf[i + 1], bearing_i, bearing_j);
      if (bearing_i.size() < 15) {
        continue;
      }

      // Build linear system: n_k = f_j × (R * f_i), n_k^T * t = 0
      Eigen::MatrixXd A(bearing_i.size(), 3);
      for (size_t k = 0; k < bearing_i.size(); k++) {
        Eigen::Vector3d rotated_fi = R_cam * bearing_i[k];
        A.row(k) = bearing_j[k].cross(rotated_fi).transpose();
      }

      // Translation direction = null space of A (smallest singular vector)
      Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
      Eigen::Vector3d t_dir_cam = svd.matrixV().col(2);

      // Transform translation direction from camera frame to world frame
      Vector3T t_dir_world = poses[i].w_from_imu.linear() * rig_from_cam * t_dir_cam.cast<float>();

      // Scale from original stereo visual translation
      Vector3T visual_t = poses[i + 1].w_from_imu.translation() - poses[i].w_from_imu.translation();
      float scale = visual_t.norm();
      if (scale < 1e-6f) {
        continue;
      }

      // Ensure sign consistency with visual translation
      Vector3T t_world = t_dir_world.normalized() * scale;
      if (t_world.dot(visual_t) < 0) t_world = -t_world;

      poses[i + 1].w_from_imu.translation() = poses[i].w_from_imu.translation() + t_world;
    }
  }

  return current_cost < initial_cost;
}

}  // namespace cuvslam::sba_imu
