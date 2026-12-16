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

// What a launcher runs with: the odometry and SLAM parameters, and the launcher's own options. The tool owns it, fills
// it from its command line, and keeps it alive while the launcher runs.

#include <cstdint>
#include <string>
#include <string_view>

#include "odometry/svo_config.h"
#include "params/field.h"
#include "params/registry.h"
#include "slam/async_slam/async_slam.h"

namespace cuvslam::launcher {

// The options of the launcher that are not library parameters. Set the library parameters with --set.
struct Options {
  // replay
  int32_t start_frame = 0;
  int32_t end_frame = -1;
  double max_fps = 10000;
  double image_drop_rate = 0;
  std::string image_drop_type = "steady";
  // frustum intersection graph
  bool allow_stereo_track_for_depth = false;
  std::string fig_depth_camera_ids = "auto";
  int32_t slam_camera = -1;
  // multisensor
  bool multisensor_use_imu = false;
  // SLAM map handling and localization
  std::string slam_copy_to_database;
  int32_t slam_copy_on_frame = -1;
  int32_t slam_load_and_localize_on_frame = -1;
  double slam_load_and_localize_timestamp = -1;
  int32_t slam_simulate_slow_map_load = 0;
  std::string slam_input_database;
  std::string slam_localize_image;
  std::string slam_localize_guess_translation;
  // diagnostics
  bool bobber = false;
  bool enable_ground_integrator = false;
  bool print_memory_usage = false;
  bool disable_full_dump = false;
};

inline constexpr params::FieldInfo kOptionsFields[] = {
    params::Field<&Options::start_frame>("start_frame").Doc("Start frame index in sequence"),
    params::Field<&Options::end_frame>("end_frame").Doc("End frame index in sequence"),
    params::Field<&Options::max_fps>("max_fps").Doc("Make a delay between the next image reading from the disk"),
    params::Field<&Options::image_drop_rate>("image_drop_rate").Doc("Image drop rate"),
    params::Field<&Options::image_drop_type>("image_drop_type").Doc("Image dropping type: steady, normal, sticky"),
    params::Field<&Options::allow_stereo_track_for_depth>("allow_stereo_track_for_depth")
        .Doc("Allow stereo 2D tracking between depth-aligned cameras and other cameras"),
    params::Field<&Options::fig_depth_camera_ids>("fig_depth_camera_ids")
        .Doc("Cameras supplying depth: 'auto' (what the rig advertises), 'none', or comma-separated ids such as '0,2'"),
    params::Field<&Options::slam_camera>("slam_camera")
        .Doc("Select single camera for slam. If -1, all cameras will be used"),
    params::Field<&Options::multisensor_use_imu>("multisensor_use_imu")
        .Doc("Treat the rig as having a single IMU: SBA becomes inertial and the IMU callback is registered"),
    params::Field<&Options::slam_copy_to_database>("slam_copy_to_database")
        .Doc("SLAM: copy the map to this database at the end or on slam_copy_on_frame. Fails with slam.map_path, which "
             "is written in place"),
    params::Field<&Options::slam_copy_on_frame>("slam_copy_on_frame").Doc("SLAM: do copy to database on this frame"),
    params::Field<&Options::slam_load_and_localize_on_frame>("slam_load_and_localize_on_frame")
        .Doc("Load and localize in the specified frame"),
    params::Field<&Options::slam_load_and_localize_timestamp>("slam_load_and_localize_timestamp")
        .Doc("Load and localize timestamp in seconds"),
    params::Field<&Options::slam_simulate_slow_map_load>("slam_simulate_slow_map_load")
        .Doc("Delay in ms after map loading."),
    params::Field<&Options::slam_input_database>("slam_input_database").Doc("SLAM: input database for localization"),
    params::Field<&Options::slam_localize_image>("slam_localize_image")
        .Doc("Image path. If empty use current frame image"),
    params::Field<&Options::slam_localize_guess_translation>("slam_localize_guess_translation")
        .Doc("Guess pose (translation) for localization. Format: \"[float, float, float]\""),
    params::Field<&Options::bobber>("bobber").Doc("Bobber: orient the camera by gravity vector"),
    params::Field<&Options::enable_ground_integrator>("enable_ground_integrator")
        .Doc("Enable postprocessing ground aligner"),
    params::Field<&Options::print_memory_usage>("print_memory_usage").Doc("Print memory usage on runtime"),
    params::Field<&Options::disable_full_dump>("disable_full_dump")
        .Doc("Disable gather 2d and 3d observations for each frame"),
};
static_assert(params::FieldCount<Options>() == std::size(kOptionsFields));

struct Setup {
  odom::Settings odometry;      // the odometry.* parameters
  slam::AsyncSlamOptions slam;  // the slam.* parameters
  Options options;
};

// The odometry.* and slam.* parameters a launcher takes, with the public defaults.
const params::Index& ParamIndex();

// Describes the parameters whose keys start with `subtree`, for --help-params.
std::string ParamHelp(std::string_view subtree);

}  // namespace cuvslam::launcher
