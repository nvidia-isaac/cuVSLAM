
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

#include "launcher/multi_camera_launcher_base.h"

#include "odometry/multisensor_odometry.h"

namespace cuvslam::launcher {
class MultisensorCameraLauncher : public MultiCameraBaseLauncher {
public:
  // Unlike the other launchers, it writes to the tool's settings: SetupTracker resolves the multisensor fields and the
  // SBA mode before the odometry reads them.
  MultisensorCameraLauncher(ICameraRig& cameraRig, Setup& setup);

protected:
  void SetupTracker(const odom::Settings& svo_settings, bool use_gpu) override;

  bool launch_vo(Isometry3T& delta, Matrix6T& pose_info) override;
  const odom::IVisualOdometry::VOFrameStat& last_vo_stat() override;

  std::unique_ptr<odom::MultisensorOdometry> tracker;

private:
  odom::Settings& settings_;  // setup_.odometry, writable
};
}  // namespace cuvslam::launcher
