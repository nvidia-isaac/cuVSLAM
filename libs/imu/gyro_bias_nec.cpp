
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

#include "imu/gyro_bias_nec.h"

#include "common/log.h"

namespace cuvslam::sba_imu {

// CLEAN-ROOM TODO(gyro-bias-nec): pair the camera-0 observations of both keyframes by track id into
// index-aligned unit bearing vectors.
void MatchObservations(const std::vector<camera::Observation>& /*obs_i*/,
                       const std::vector<camera::Observation>& /*obs_j*/, std::vector<Eigen::Vector3d>& /*bearing_i*/,
                       std::vector<Eigen::Vector3d>& /*bearing_j*/) {}

// CLEAN-ROOM TODO(gyro-bias-nec): estimate the gyroscope bias from the normalized epipolar constraint.
Vector3T SolveGyroBiasNec(const std::vector<Pose>& /*poses*/,
                          const std::vector<std::vector<camera::Observation>>& /*observations_per_kf*/,
                          const Eigen::Matrix3d& /*Rbc*/) {
  TraceDebug("SolveGyroBiasNec: not implemented, returning a zero gyroscope bias");
  return Vector3T::Zero();
}

}  // namespace cuvslam::sba_imu
