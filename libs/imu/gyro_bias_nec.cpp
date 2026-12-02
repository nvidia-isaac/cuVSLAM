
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

// References:
// [1] L. Kneip, S. Lynen, "Direct Optimization of Frame-to-Frame Rotation", ICCV 2013.
// [2] Y. He et al., "A Rotation-Translation-Decoupled Solution for Robust and Efficient Visual-Inertial
//     Initialization", CVPR 2023.
// [3] C. Forster et al., "On-Manifold Preintegration for Real-Time Visual-Inertial Odometry", T-RO 2017.

#include "imu/gyro_bias_nec.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "Eigen/Cholesky"
#include "Eigen/Eigenvalues"
#include "Eigen/Geometry"

#include "common/log.h"
#include "imu/opengv_eigensolver.h"

namespace cuvslam::sba_imu {
namespace {

// Rbc is the extrinsic rotation of camera 0, so only its observations are paired.
constexpr CameraId kNecCamera = 0;

// Five correspondences fix a relative rotation together with a translation direction; three times as many average
// out tracking noise.
constexpr size_t kMinMatchesPerPair = 15;

// The cost of a single pair has local minima where a rotation mimics its translation ([1], Section 4.2); pairs with
// different motion rarely share them.
constexpr size_t kMinPairs = 2;

// Over an interval dt in which the body turns by theta, the first-order bias correction misses, to leading order, a
// rotation of at most |db * dt|^2 * theta / 12 (Baker-Campbell-Hausdorff). For a bias change db up to 0.1 rad/s and
// theta up to 1 rad, 2 s keeps that below 2% of the correction.
constexpr float kMaxPreintegrationIntervalS = 2.f;

// Levenberg-Marquardt settings, with the bias in rad/s.
constexpr double kDerivativeStep = 1e-4;  // central differences
constexpr double kStepTolerance = 1e-6;   // an accepted step this short ends the iteration
constexpr int kMaxIterations = 50;        // including those whose steps are all rejected
constexpr double kInitialDamping = 1e-4;  // relative to the largest diagonal entry of a Hessian
constexpr double kMinDamping = 1e-9;
constexpr double kMaxDamping = 1e6;  // no cost decrease up to this damping ends the iteration

// xy are undistorted normalized image coordinates of a camera looking along +z.
Eigen::Vector3d BearingFromXy(const Vector2T& xy) { return Eigen::Vector3d(xy.x(), xy.y(), 1.0).normalized(); }

Eigen::Matrix3d ExpSO3(const Eigen::Vector3d& rotation_vector) {
  const double angle = rotation_vector.norm();
  if (angle == 0.0) {
    return Eigen::Matrix3d::Identity();
  }
  return Eigen::AngleAxisd(angle, rotation_vector / angle).toRotationMatrix();
}

// What two consecutive keyframes i and j = i + 1 contribute to the cost.
struct KeyframePair {
  // Summation terms of the matched bearings with keyframe i as the first view ([1], Section 2.4).
  Eigen::Matrix3d xxF, yyF, zzF, xyF, yzF, zxF;
  // Preintegrated rotation imu_i_from_imu_j, its gyro bias Jacobian, and the bias it was integrated with.
  Eigen::Matrix3d delta_rotation;
  Eigen::Matrix3d bias_jacobian;
  Eigen::Vector3d integration_bias;
};

// cam_i_from_cam_j for the given gyro bias: the rotation that composeM expects.
Eigen::Matrix3d CameraRotation(const KeyframePair& pair, const Eigen::Matrix3d& Rbc, const Eigen::Vector3d& gyro_bias) {
  // [3], Eq. (44); [2], Eq. (3).
  const Eigen::Matrix3d imu_i_from_imu_j =
      pair.delta_rotation * ExpSO3(pair.bias_jacobian * (gyro_bias - pair.integration_bias));
  // [2], Eqs. (5) and (6).
  return Rbc.transpose() * imu_i_from_imu_j * Rbc;
}

Eigen::Matrix3d ComposeM(const KeyframePair& pair, const Eigen::Matrix3d& Rbc, const Eigen::Vector3d& gyro_bias) {
  return opengv_eigensolver::composeM(pair.xxF, pair.yyF, pair.zzF, pair.xyF, pair.yzF, pair.zxF,
                                      CameraRotation(pair, Rbc, gyro_bias));
}

// [2], Eq. (8): the sum over the pairs of the smallest eigenvalue of M ([1], Eq. (2)).
double Cost(const std::vector<KeyframePair>& pairs, const Eigen::Matrix3d& Rbc, const Eigen::Vector3d& gyro_bias) {
  double cost = 0.0;
  for (const KeyframePair& pair : pairs) {
    cost += opengv_eigensolver::getSmallestEV(ComposeM(pair, Rbc, gyro_bias));
  }
  return cost;
}

// The eigenvector of the smallest eigenvalue of each pair's M, which is its translation direction ([1], Section 2.2).
std::vector<Eigen::Vector3d> TranslationDirections(const std::vector<KeyframePair>& pairs, const Eigen::Matrix3d& Rbc,
                                                   const Eigen::Vector3d& gyro_bias) {
  std::vector<Eigen::Vector3d> directions;
  directions.reserve(pairs.size());
  for (const KeyframePair& pair : pairs) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(ComposeM(pair, Rbc, gyro_bias));
    directions.push_back(eigen.eigenvectors().col(0));
  }
  return directions;
}

// The sum over the pairs of t^T M t for fixed unit vectors t. The smallest eigenvalue is the minimum of t^T M t over
// unit t, so this bounds Cost from above and equals it where every t is the translation direction.
double UpperBound(const std::vector<KeyframePair>& pairs, const Eigen::Matrix3d& Rbc,
                  const std::vector<Eigen::Vector3d>& directions, const Eigen::Vector3d& gyro_bias) {
  double bound = 0.0;
  for (size_t p = 0; p < pairs.size(); p++) {
    bound += directions[p].dot(ComposeM(pairs[p], Rbc, gyro_bias) * directions[p]);
  }
  return bound;
}

// Gradient and Hessian of a cost at the current bias.
struct QuadraticModel {
  Eigen::Vector3d gradient;
  Eigen::Matrix3d hessian;
};

// Central differences of f around x.
template <typename Function>
QuadraticModel Differentiate(const Function& f, const Eigen::Vector3d& x) {
  const double h = kDerivativeStep;
  const double f_x = f(x);
  QuadraticModel model;
  for (int a = 0; a < 3; a++) {
    const Eigen::Vector3d da = h * Eigen::Vector3d::Unit(a);
    const double forward = f(x + da);
    const double backward = f(x - da);
    model.gradient(a) = (forward - backward) / (2.0 * h);
    model.hessian(a, a) = (forward - 2.0 * f_x + backward) / (h * h);
    for (int c = 0; c < a; c++) {
      const Eigen::Vector3d dc = h * Eigen::Vector3d::Unit(c);
      model.hessian(a, c) = (f(x + da + dc) - f(x + da - dc) - f(x - da + dc) + f(x - da - dc)) / (4.0 * h * h);
      model.hessian(c, a) = model.hessian(a, c);
    }
  }
  return model;
}

// Minimizer of the model with its Hessian damped by damping * s * I, s being the largest diagonal entry. Fails if the
// damped Hessian is not positive definite.
bool DampedStep(const QuadraticModel& model, double damping, Eigen::Vector3d& step) {
  const double scale = model.hessian.diagonal().cwiseAbs().maxCoeff();
  if (scale == 0.0) {
    return false;
  }
  const Eigen::LLT<Eigen::Matrix3d> llt(model.hessian + damping * scale * Eigen::Matrix3d::Identity());
  if (llt.info() != Eigen::Success) {
    return false;
  }
  step = llt.solve(-model.gradient);
  return true;
}

struct Solution {
  Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
  double initial_cost = 0.0;
  double final_cost = 0.0;
  int iterations = 0;
};

// Levenberg-Marquardt on [2], Eq. (8), from a zero bias ([2], Section 4.1), with derivatives by central differences.
// Every iteration solves the damped system for two models and keeps the step that lowers Cost more:
// - Cost itself, with its second derivatives as in [1], Section 3.1. This converges fast near the minimum, along the
//   shallow valley where rotation trades off against the translation direction, but the Hessian turns strongly
//   negative where the two smallest eigenvalues of M come close.
// - UpperBound with the translation directions of the current bias: the least-squares cost of the residuals t^T n
//   ([1], Eq. (1)) for fixed t. It has the same gradient there and a Hessian close to positive semi-definite, and a
//   step that lowers it lowers Cost.
// Returns false on a non-finite value.
bool Minimize(const std::vector<KeyframePair>& pairs, const Eigen::Matrix3d& Rbc, Solution& solution) {
  solution = Solution();
  double cost = Cost(pairs, Rbc, solution.gyro_bias);
  if (!std::isfinite(cost)) {
    return false;
  }
  solution.initial_cost = cost;

  QuadraticModel models[2];
  bool models_stale = true;
  double damping = kInitialDamping;
  while (solution.iterations < kMaxIterations) {
    solution.iterations++;
    if (models_stale) {
      const std::vector<Eigen::Vector3d> directions = TranslationDirections(pairs, Rbc, solution.gyro_bias);
      const auto cost_at = [&](const Eigen::Vector3d& b) { return Cost(pairs, Rbc, b); };
      const auto bound_at = [&](const Eigen::Vector3d& b) { return UpperBound(pairs, Rbc, directions, b); };
      models[0] = Differentiate(cost_at, solution.gyro_bias);
      models[1] = Differentiate(bound_at, solution.gyro_bias);
      for (const QuadraticModel& model : models) {
        if (!model.gradient.allFinite() || !model.hessian.allFinite()) {
          return false;
        }
      }
      models_stale = false;
    }

    bool any_step = false;
    bool all_steps_short = true;
    double best_cost = cost;
    Eigen::Vector3d best_step = Eigen::Vector3d::Zero();
    for (const QuadraticModel& model : models) {
      Eigen::Vector3d step;
      if (!DampedStep(model, damping, step)) {
        continue;
      }
      any_step = true;
      all_steps_short = all_steps_short && step.norm() < kStepTolerance;
      const double trial_cost = Cost(pairs, Rbc, solution.gyro_bias + step);
      if (trial_cost < best_cost) {
        best_cost = trial_cost;
        best_step = step;
      }
    }

    if (best_cost < cost) {
      solution.gyro_bias += best_step;
      cost = best_cost;
      if (best_step.norm() < kStepTolerance) {
        break;
      }
      damping = std::max(0.1 * damping, kMinDamping);
      models_stale = true;
    } else {
      if (any_step && all_steps_short) {
        break;
      }
      damping *= 10.0;
      if (damping > kMaxDamping) {
        break;
      }
    }
  }
  solution.final_cost = cost;
  return true;
}

}  // namespace

void MatchObservations(const std::vector<camera::Observation>& obs_i, const std::vector<camera::Observation>& obs_j,
                       std::vector<Eigen::Vector3d>& bearing_i, std::vector<Eigen::Vector3d>& bearing_j) {
  bearing_i.clear();
  bearing_j.clear();

  // The lists come from the map and need not be sorted by track id. The first occurrence of a track wins.
  std::unordered_map<TrackId, const camera::Observation*> second_by_track;
  second_by_track.reserve(obs_j.size());
  for (const camera::Observation& obs : obs_j) {
    if (obs.cam_id == kNecCamera && obs.xy.allFinite()) {
      second_by_track.emplace(obs.id, &obs);
    }
  }

  for (const camera::Observation& first : obs_i) {
    if (first.cam_id != kNecCamera || !first.xy.allFinite()) {
      continue;
    }
    const auto match = second_by_track.find(first.id);
    if (match == second_by_track.end()) {
      continue;
    }
    bearing_i.push_back(BearingFromXy(first.xy));
    bearing_j.push_back(BearingFromXy(match->second->xy));
    second_by_track.erase(match);
  }
}

Vector3T SolveGyroBiasNec(const std::vector<Pose>& poses,
                          const std::vector<std::vector<camera::Observation>>& observations_per_kf,
                          const Eigen::Matrix3d& Rbc) {
  if (observations_per_kf.size() != poses.size()) {
    TraceDebug("SolveGyroBiasNec: %zu observation lists for %zu keyframes, returning a zero gyroscope bias",
               observations_per_kf.size(), poses.size());
    return Vector3T::Zero();
  }
  if (!Rbc.allFinite()) {
    TraceDebug("SolveGyroBiasNec: non-finite camera-to-IMU rotation, returning a zero gyroscope bias");
    return Vector3T::Zero();
  }

  std::vector<KeyframePair> pairs;
  std::vector<Eigen::Vector3d> bearings_i;
  std::vector<Eigen::Vector3d> bearings_j;
  for (size_t i = 0; i + 1 < poses.size(); i++) {
    const IMUPreintegration& preintegration = poses[i].preintegration;
    const float interval_s = preintegration.GetDeltaT_s();
    if (preintegration.empty() || !(interval_s > 0.f) || interval_s > kMaxPreintegrationIntervalS) {
      continue;
    }
    if (!preintegration.dR.allFinite() || !preintegration.JRg.allFinite() ||
        !preintegration.GetOriginalGyroBias().allFinite()) {
      continue;
    }
    MatchObservations(observations_per_kf[i], observations_per_kf[i + 1], bearings_i, bearings_j);
    if (bearings_i.size() < kMinMatchesPerPair) {
      continue;
    }

    KeyframePair& pair = pairs.emplace_back();
    opengv_eigensolver::fillSummationTerms(bearings_i, bearings_j, pair.xxF, pair.yyF, pair.zzF, pair.xyF, pair.yzF,
                                           pair.zxF);
    pair.delta_rotation = preintegration.dR.cast<double>();
    pair.bias_jacobian = preintegration.JRg.cast<double>();
    pair.integration_bias = preintegration.GetOriginalGyroBias().cast<double>();
  }
  if (pairs.size() < kMinPairs) {
    TraceDebug("SolveGyroBiasNec: %zu usable keyframe pairs, need %zu, returning a zero gyroscope bias", pairs.size(),
               kMinPairs);
    return Vector3T::Zero();
  }

  Solution solution;
  if (!Minimize(pairs, Rbc, solution)) {
    TraceDebug("SolveGyroBiasNec: non-finite cost over %zu keyframe pairs, returning a zero gyroscope bias",
               pairs.size());
    return Vector3T::Zero();
  }
  TraceDebug("SolveGyroBiasNec: %zu keyframe pairs, %d iterations, cost %.3e -> %.3e, bias (%.6f, %.6f, %.6f) rad/s",
             pairs.size(), solution.iterations, solution.initial_cost, solution.final_cost, solution.gyro_bias.x(),
             solution.gyro_bias.y(), solution.gyro_bias.z());
  return solution.gyro_bias.cast<float>();
}

}  // namespace cuvslam::sba_imu
