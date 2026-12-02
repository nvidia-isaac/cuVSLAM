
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

/*
 * Portions of this file are adapted from OpenGV, https://github.com/laurentkneip/opengv, commit
 * 91f4b19c73450833a40e463ad3648aae80b3a7f3, and are subject to the following notice:
 */
/******************************************************************************
 * Author:   Laurent Kneip                                                    *
 * Contact:  kneip.laurent@gmail.com                                          *
 * License:  Copyright (c) 2013 Laurent Kneip, ANU. All rights reserved.      *
 *                                                                            *
 * Redistribution and use in source and binary forms, with or without         *
 * modification, are permitted provided that the following conditions         *
 * are met:                                                                   *
 * * Redistributions of source code must retain the above copyright           *
 *   notice, this list of conditions and the following disclaimer.            *
 * * Redistributions in binary form must reproduce the above copyright        *
 *   notice, this list of conditions and the following disclaimer in the      *
 *   documentation and/or other materials provided with the distribution.     *
 * * Neither the name of ANU nor the names of its contributors may be         *
 *   used to endorse or promote products derived from this software without   *
 *   specific prior written permission.                                       *
 *                                                                            *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"*
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE  *
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE *
 * ARE DISCLAIMED. IN NO EVENT SHALL ANU OR THE CONTRIBUTORS BE LIABLE        *
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL *
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR *
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER *
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT         *
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY  *
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF     *
 * SUCH DAMAGE.                                                               *
 ******************************************************************************/
/*
 * NVIDIA changes to the OpenGV code are listed in opengv_eigensolver.h.
 */

#include "imu/opengv_eigensolver.h"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace cuvslam::sba_imu::opengv_eigensolver {

SummationTerms fillSummationTerms(const std::vector<Eigen::Vector3d>& bearings1,
                                  const std::vector<Eigen::Vector3d>& bearings2) {
  assert(bearings1.size() == bearings2.size());

  SummationTerms terms;

  // Fill summation terms
  for (size_t i = 0; i < bearings1.size(); i++) {
    const Eigen::Vector3d& f1 = bearings1[i];
    const Eigen::Vector3d& f2 = bearings2[i];
    Eigen::Matrix3d F = f2 * f2.transpose();

    terms.xxF = terms.xxF + f1[0] * f1[0] * F;
    terms.yyF = terms.yyF + f1[1] * f1[1] * F;
    terms.zzF = terms.zzF + f1[2] * f1[2] * F;
    terms.xyF = terms.xyF + f1[0] * f1[1] * F;
    terms.yzF = terms.yzF + f1[1] * f1[2] * F;
    terms.zxF = terms.zxF + f1[2] * f1[0] * F;
  }
  return terms;
}

Eigen::Matrix3d composeM(const SummationTerms& terms, const Eigen::Matrix3d& R) {
  const Eigen::Matrix3d& xxF = terms.xxF;
  const Eigen::Matrix3d& yyF = terms.yyF;
  const Eigen::Matrix3d& zzF = terms.zzF;
  const Eigen::Matrix3d& xyF = terms.xyF;
  const Eigen::Matrix3d& yzF = terms.yzF;
  const Eigen::Matrix3d& zxF = terms.zxF;

  Eigen::Matrix3d M;

  // Fill the matrix M using the precomputed summation terms
  double temp;
  temp = R.row(2) * yyF * R.row(2).transpose();
  M(0, 0) = temp;
  temp = -2.0 * R.row(2) * yzF * R.row(1).transpose();
  M(0, 0) += temp;
  temp = R.row(1) * zzF * R.row(1).transpose();
  M(0, 0) += temp;

  temp = R.row(2) * yzF * R.row(0).transpose();
  M(0, 1) = temp;
  temp = -1.0 * R.row(2) * xyF * R.row(2).transpose();
  M(0, 1) += temp;
  temp = -1.0 * R.row(1) * zzF * R.row(0).transpose();
  M(0, 1) += temp;
  temp = R.row(1) * zxF * R.row(2).transpose();
  M(0, 1) += temp;

  temp = R.row(2) * xyF * R.row(1).transpose();
  M(0, 2) = temp;
  temp = -1.0 * R.row(2) * yyF * R.row(0).transpose();
  M(0, 2) += temp;
  temp = -1.0 * R.row(1) * zxF * R.row(1).transpose();
  M(0, 2) += temp;
  temp = R.row(1) * yzF * R.row(0).transpose();
  M(0, 2) += temp;

  temp = R.row(0) * zzF * R.row(0).transpose();
  M(1, 1) = temp;
  temp = -2.0 * R.row(0) * zxF * R.row(2).transpose();
  M(1, 1) += temp;
  temp = R.row(2) * xxF * R.row(2).transpose();
  M(1, 1) += temp;

  temp = R.row(0) * zxF * R.row(1).transpose();
  M(1, 2) = temp;
  temp = -1.0 * R.row(0) * yzF * R.row(0).transpose();
  M(1, 2) += temp;
  temp = -1.0 * R.row(2) * xxF * R.row(1).transpose();
  M(1, 2) += temp;
  temp = R.row(2) * xyF * R.row(0).transpose();
  M(1, 2) += temp;

  temp = R.row(1) * xxF * R.row(1).transpose();
  M(2, 2) = temp;
  temp = -2.0 * R.row(0) * xyF * R.row(1).transpose();
  M(2, 2) += temp;
  temp = R.row(0) * yyF * R.row(0).transpose();
  M(2, 2) += temp;

  M(1, 0) = M(0, 1);
  M(2, 0) = M(0, 2);
  M(2, 1) = M(1, 2);

  return M;
}

double getSmallestEV(const Eigen::Matrix3d& matrix) {
  // The closed form loses the spread of eigenvalues that are close relative to their mean, so it is applied to M,
  // whose eigenvalues are those of the matrix minus their mean.
  const double mean = matrix.trace() / 3.0;
  const Eigen::Matrix3d M = matrix - mean * Eigen::Matrix3d::Identity();

  // Retrieve the smallest Eigenvalue by the following closed form solution
  double b = -M(0, 0) - M(1, 1) - M(2, 2);
  double c =
      -pow(M(0, 2), 2) - pow(M(1, 2), 2) - pow(M(0, 1), 2) + M(0, 0) * M(1, 1) + M(0, 0) * M(2, 2) + M(1, 1) * M(2, 2);
  double d = M(1, 1) * pow(M(0, 2), 2) + M(0, 0) * pow(M(1, 2), 2) + M(2, 2) * pow(M(0, 1), 2) -
             M(0, 0) * M(1, 1) * M(2, 2) - 2 * M(0, 1) * M(1, 2) * M(0, 2);

  double s = 2 * pow(b, 3) - 9 * b * c + 27 * d;
  double t = 4 * pow((pow(b, 2) - 3 * c), 3);

  // t is zero exactly when all three eigenvalues are equal, which leaves s/sqrt(t) undefined
  if (t <= 0.0) {
    return mean - b / 3.0;
  }

  double alpha = acos(std::clamp(s / sqrt(t), -1.0, 1.0));
  double beta = alpha / 3;
  double y = cos(beta);

  double r = 0.5 * sqrt(t);
  double w = pow(r, (1.0 / 3.0));

  double k = w * y;
  double smallestEV = (-b - 2 * k) / 3;
  return mean + smallestEV;
}

}  // namespace cuvslam::sba_imu::opengv_eigensolver
