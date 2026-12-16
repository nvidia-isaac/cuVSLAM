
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

#include <vector>

#include "cuvslam/cuvslam2.h"

#include <string>

namespace cuvslam {

struct TestingSettings {
  std::string data_folder;
  std::vector<uint8_t> camera_ids;
  int start_frame = 0;
  float max_fps = 0.;
  bool use_gpu_mem = false;
  bool print_nan_on_failure = true;
  bool enable_slam = false;
  std::string odom_poses_file;
  std::string slam_poses_file;
};

bool DoesEdexExist(const std::string& data_folder);

bool DoesEdexHaveImu(const std::string& data_folder);

// The odometry parameters a test varies; the SLAM parameters follow from them.
struct TestConfig {
  std::string multicam_mode = "precision";    // a value of odometry.sof.multicam_mode
  std::string odometry_mode = "multicamera";  // a value of odometry.odometry_mode
  bool use_gpu = IsCudaBuild();
  bool use_motion_model = true;
  bool use_denoising = false;
  bool rectified_stereo_camera = false;
  bool enable_observations_export = false;
  bool enable_landmarks_export = false;
  bool enable_final_landmarks_export = false;

  std::vector<ParamValue> OdometryParams() const;
  // SLAM on the same device as odometry and in the calling thread like it; reading internals in some tests.
  std::vector<ParamValue> SlamParams() const;
};

bool TrackEdexApi2(const TestingSettings& settings, const TestConfig& cfg);

}  // namespace cuvslam
