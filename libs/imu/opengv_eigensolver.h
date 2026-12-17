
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
 * NVIDIA changes to the OpenGV code, licensed under the NVIDIA Community License above:
 * - fillSummationTerms is the summation loop of relative_pose::eigensolver() in src/relative_pose/methods.cpp,
 *   as a function of two bearing vector lists with unit weights that returns the six terms as SummationTerms.
 * - composeM, from src/relative_pose/modules/eigensolver/modules.cpp, takes the SummationTerms and a rotation
 *   matrix instead of Cayley parameters, so M is not scaled by the unnormalized Cayley rotation.
 * - getSmallestEV, from the same file, takes the matrix, applies the closed form to it minus its mean eigenvalue,
 *   returns its triple eigenvalue when the closed form degenerates, and clamps the arccosine argument.
 * - The code is reformatted and placed in this namespace.
 */

#pragma once

#include <vector>

#include "common/include_eigen.h"

namespace cuvslam::sba_imu::opengv_eigensolver {

// Summation terms over index-aligned bearing vector pairs (f1[i], f2[i]) with F = f2[i] f2[i]^T:
// xxF = sum(f1x^2 F), yyF = sum(f1y^2 F), zzF = sum(f1z^2 F), xyF = sum(f1x f1y F), yzF = sum(f1y f1z F),
// zxF = sum(f1z f1x F).
struct SummationTerms {
  Eigen::Matrix3d xxF = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d yyF = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d zzF = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d xyF = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d yzF = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d zxF = Eigen::Matrix3d::Zero();
};

// The summation terms of two bearing vector lists of the same size.
SummationTerms fillSummationTerms(const std::vector<Eigen::Vector3d>& bearings1,
                                  const std::vector<Eigen::Vector3d>& bearings2);

// M = sum(n n^T) with n = f1 x (R f2), from the summation terms, where R rotates vectors of the second view into
// the frame of the first.
Eigen::Matrix3d composeM(const SummationTerms& terms, const Eigen::Matrix3d& R);

// Smallest eigenvalue of a symmetric matrix, in closed form.
double getSmallestEV(const Eigen::Matrix3d& matrix);

}  // namespace cuvslam::sba_imu::opengv_eigensolver
