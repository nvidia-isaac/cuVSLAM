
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
#include <random>
#include <vector>

#include "Eigen/Eigenvalues"
#include "Eigen/Geometry"
#include "gtest/gtest.h"

#include "imu/opengv_eigensolver.h"

namespace cuvslam::sba_imu::opengv_eigensolver {
namespace {

Eigen::Vector3d RandomUnitVector(std::mt19937& rng) {
  std::normal_distribution<double> normal;
  return Eigen::Vector3d(normal(rng), normal(rng), normal(rng)).normalized();
}

Eigen::Matrix3d RandomRotation(std::mt19937& rng) {
  std::normal_distribution<double> normal;
  return Eigen::Quaterniond(normal(rng), normal(rng), normal(rng), normal(rng)).normalized().toRotationMatrix();
}

Eigen::Matrix3d ComposeMFromSums(const std::vector<Eigen::Vector3d>& f1, const std::vector<Eigen::Vector3d>& f2,
                                 const Eigen::Matrix3d& R) {
  return composeM(fillSummationTerms(f1, f2), R);
}

Eigen::Matrix3d SumOfNormalOuterProducts(const std::vector<Eigen::Vector3d>& f1, const std::vector<Eigen::Vector3d>& f2,
                                         const Eigen::Matrix3d& R) {
  Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
  for (size_t i = 0; i < f1.size(); i++) {
    const Eigen::Vector3d n = f1[i].cross(R * f2[i]);
    M += n * n.transpose();
  }
  return M;
}

TEST(OpenGVEigensolver, ComposeMEqualsSumOfNormalOuterProducts) {
  std::mt19937 rng(1);
  for (int trial = 0; trial < 20; trial++) {
    std::vector<Eigen::Vector3d> f1, f2;
    for (int i = 0; i < 50; i++) {
      f1.push_back(RandomUnitVector(rng));
      f2.push_back(RandomUnitVector(rng));
    }
    const Eigen::Matrix3d R = RandomRotation(rng);

    const Eigen::Matrix3d expected = SumOfNormalOuterProducts(f1, f2, R);
    EXPECT_LT((ComposeMFromSums(f1, f2, R) - expected).cwiseAbs().maxCoeff(), 1e-12 * expected.norm());
  }
}

TEST(OpenGVEigensolver, SmallestEigenvalueMatchesEigenSolver) {
  std::mt19937 rng(2);
  for (int trial = 0; trial < 100; trial++) {
    std::vector<Eigen::Vector3d> f1, f2;
    for (int i = 0; i < 30; i++) {
      f1.push_back(RandomUnitVector(rng));
      f2.push_back(RandomUnitVector(rng));
    }
    const Eigen::Matrix3d M = SumOfNormalOuterProducts(f1, f2, RandomRotation(rng));

    const double expected = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(M).eigenvalues()(0);
    EXPECT_NEAR(getSmallestEV(M), expected, 1e-9 * M.norm());
  }
}

TEST(OpenGVEigensolver, SmallestEigenvalueOfTripleEigenvalue) {
  EXPECT_EQ(getSmallestEV(Eigen::Matrix3d::Zero()), 0.0);
  EXPECT_NEAR(getSmallestEV(2.5 * Eigen::Matrix3d::Identity()), 2.5, 1e-12);
}

TEST(OpenGVEigensolver, SmallestEigenvalueOfNearTripleEigenvalue) {
  // b * b - 3 * c of this matrix rounds to zero unless the closed form gets it minus its mean eigenvalue.
  const double half_spread = std::ldexp(1.0, -27);
  const Eigen::Matrix3d diagonal = Eigen::Vector3d(1 - half_spread, 1, 1 + half_spread).asDiagonal();
  EXPECT_NEAR(getSmallestEV(diagonal), 1 - half_spread, 1e-12);

  std::mt19937 rng(4);
  for (double spread : {1e-5, 1e-8}) {
    for (int trial = 0; trial < 50; trial++) {
      const Eigen::Matrix3d Q = RandomRotation(rng);
      const Eigen::Matrix3d M = Q * Eigen::Vector3d(1, 1 + spread, 1 + 2 * spread).asDiagonal() * Q.transpose();
      EXPECT_NEAR(getSmallestEV(M), 1.0, 1e-12) << "spread " << spread;
    }
  }
}

TEST(OpenGVEigensolver, TrueRelativeRotationMakesNormalsCoplanar) {
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> lateral(-2.0, 2.0);
  std::uniform_real_distribution<double> depth(2.0, 10.0);

  // A point X2 in the second view is X1 = R * X2 + t in the first.
  const Eigen::Matrix3d R = Eigen::AngleAxisd(0.2, Eigen::Vector3d(0.3, 1.0, -0.2).normalized()).toRotationMatrix();
  const Eigen::Vector3d t(0.5, -0.1, 0.2);

  std::vector<Eigen::Vector3d> f1, f2;
  for (int i = 0; i < 40; i++) {
    const Eigen::Vector3d X1(lateral(rng), lateral(rng), depth(rng));
    f1.push_back(X1.normalized());
    f2.push_back((R.transpose() * (X1 - t)).normalized());
  }

  const double at_truth = getSmallestEV(ComposeMFromSums(f1, f2, R));
  const Eigen::Matrix3d perturbation = Eigen::AngleAxisd(0.01, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const double perturbed = getSmallestEV(ComposeMFromSums(f1, f2, R * perturbation));

  EXPECT_NEAR(at_truth, 0.0, 1e-12);
  EXPECT_GT(perturbed, 1e-6);
}

}  // namespace
}  // namespace cuvslam::sba_imu::opengv_eigensolver
