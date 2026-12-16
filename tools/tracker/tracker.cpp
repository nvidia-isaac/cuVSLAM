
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

#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include "camera_rig_edex/blackout_oscillator_filter.h"
#include "camera_rig_edex/repeated_camera_rig_edex.h"
#include "camera_rig_edex/shuttle_camera_rig_edex.h"
#include "common/coordinate_system.h"
#include "common/environment.h"
#include "common/include_json.h"
#include "common/log_types.h"
#include "common/rerun.h"
#include "edex/edex.h"
#include "launcher/launcher_create.h"
#include "launcher/launcher_options.h"
#include "log/log.h"
#include "odometry/svo_config.h"
#include "params/command_line.h"
#include "utils/image_loader.h"
#include "visualizer/visualizer.hpp"

namespace {

using cuvslam::params::Field;

// The options of this tool. The odometry and SLAM parameters come from --set and --profile, see --help-params.
struct Options {
  std::string logger_filename;
  std::string edex;
  std::string edex_filename = "stereo.edex";
  std::string output_edex;
  std::string output_poses;
  std::string gt_file;
  int32_t camera_id = 0;
  bool verbose = true;
  bool use_slam = false;
  bool filter_tracks = true;
  bool use_seq_path = true;
  int32_t sequence_num_repeats = 1;
  std::string repeat_type;
  int32_t blackout_oscillator = 0;
  int32_t blackout_oscillator_duration = 10;
  // the image area to use, which the public API takes from the rig's cameras
  int32_t border_top = 0;
  int32_t border_bottom = 0;
  int32_t border_left = 0;
  int32_t border_right = 0;
  std::string sba_mode = "auto";
  cuvslam::launcher::Options launcher;
  cuvslam::utils::ImageLoadOptions image_loading;
};

inline constexpr cuvslam::params::FieldInfo kOptionsFields[] = {
    Field<&Options::logger_filename>("logger_filename").Doc("Log filename"),
    Field<&Options::edex>("edex").Doc("Path to folder with edex_file"),
    Field<&Options::edex_filename>("edex_filename").Doc("Edex filename"),
    Field<&Options::output_edex>("output_edex").Doc("Path to output edex file. If empty, no output edex is stored."),
    Field<&Options::output_poses>("output_poses")
        .Doc("Path to output poses file (KITTI format). If empty, no poses are stored."),
    Field<&Options::gt_file>("gt_file").Doc(
        "Path to ground truth poses file (KITTI format). If empty, no GT comparison."),
    Field<&Options::camera_id>("camera_id").Doc("camera_id"),
    Field<&Options::verbose>("verbose").Doc("Enable verbosity"),
    Field<&Options::use_slam>("use_slam").Doc("use slam"),
    Field<&Options::filter_tracks>("filter_tracks").Doc("Filter 2D tracks"),
    Field<&Options::use_seq_path>("use_seq_path").Doc("Search for edex file inside CUVSLAM_DATASETS path"),
    Field<&Options::sequence_num_repeats>("sequence_num_repeats").Doc("How many times repeat the sequence"),
    Field<&Options::repeat_type>("repeat_type").Doc("Type of repeating the sequence: '', 'Repeat' or 'Shuttle'"),
    Field<&Options::blackout_oscillator>("blackout_oscillator").Doc("Do blackout each [blackout_oscillator] frame"),
    Field<&Options::blackout_oscillator_duration>("blackout_oscillator_duration")
        .Doc("Number of blackouted frames in each series"),
    Field<&Options::border_top>("border_top").Doc("Top border to ignore in pixels"),
    Field<&Options::border_bottom>("border_bottom").Doc("Bottom border to ignore in pixels"),
    Field<&Options::border_left>("border_left").Doc("Left border to ignore in pixels"),
    Field<&Options::border_right>("border_right").Doc("Right border to ignore in pixels"),
    Field<&Options::sba_mode>("sba_mode")
        .Doc("SBA mode: auto (from odometry.odometry_mode and odometry.use_gpu), none, cpu, gpu, imu or imugpu"),
    cuvslam::params::Group<&Options::launcher>("", cuvslam::launcher::kOptionsFields),
    cuvslam::params::Group<&Options::image_loading>("", cuvslam::utils::kImageLoadOptionsFields),
};
static_assert(cuvslam::params::FieldCount<Options>() == std::size(kOptionsFields));

constexpr char kUsage[] =
    "Usage: tracker --edex FOLDER [--edex_filename FILE] [options] [--set KEY=VALUE]... [--profile FILE]...\n\n"
    "Tracks an EDEX recording with the internal launcher. Unlike the public API, this tool defaults to "
    "odometry.sof.multicam_mode=moderate, odometry.sba.async=false and slam.reproduce_mode=true; --set changes them. "
    "For "
    "example --set odometry.odometry_mode=inertial.";

bool ParseSbaMode(const std::string& text, cuvslam::sba::Mode* mode) {
  using cuvslam::sba::Mode;
  if (text == "cpu") {
    *mode = Mode::OriginalCPU;
  } else if (text == "gpu") {
    *mode = Mode::OriginalGPU;
  } else if (text == "imu") {
    *mode = Mode::InertialCPU;
  } else if (text == "imugpu") {
    *mode = Mode::InertialGPU;
  } else if (text == "none") {
    *mode = Mode::Disabled;
  } else {
    return false;
  }
  *mode = cuvslam::sba::SupportedMode(*mode);
  return true;
}

// Sets the values that the public API takes from the rig or derives from other parameters.
bool ApplyOptions(const Options& options, cuvslam::odom::Settings& settings) {
  cuvslam::sof::Settings& sof = settings.sof_settings;
  sof.border_top = options.border_top;
  sof.border_bottom = options.border_bottom;
  sof.border_left = options.border_left;
  sof.border_right = options.border_right;
  settings.verbose = options.verbose;
  if (options.sba_mode == "auto") {
    settings.sba_settings.mode =
        cuvslam::sba::SelectMode(settings.odometry_mode == cuvslam::odom::OdometryMode::Inertial, settings.use_gpu);
    return true;
  }
  return ParseSbaMode(options.sba_mode, &settings.sba_settings.mode);
}

Options g_options;

}  // namespace

using namespace cuvslam;
using namespace Json;
using namespace JsonUtils;

int main(int argC, char** ppArgV) {
  std::cout << "Welcome to nVidia cuVSLAM tracker.\n\n";
  Trace::SetVerbosity(Trace::Verbosity::Debug);
  std::vector<char*> all_args(ppArgV, ppArgV + argC);

  // The launcher reads the setup for the whole run, so it lives as long as main.
  launcher::Setup setup;
  setup.odometry.sof_settings.multicam_mode = camera::MulticameraMode::Moderate;
  setup.odometry.sba_settings.async = false;
  setup.slam.reproduce_mode = true;
  params::CommandLine command_line;
  if (const std::optional<int> exit_code = params::ParseCommandLine(argC, ppArgV, kUsage, kOptionsFields, &g_options,
                                                                    &command_line, launcher::ParamHelp)) {
    return *exit_code;
  }
  if (!command_line.arguments.empty()) {
    std::cout << "Unexpected argument: " << command_line.arguments.front() << "\n" << kUsage << std::endl;
    return EXIT_FAILURE;
  }
  std::string params_error;
  if (!params::ApplyCommandLine(
          launcher::ParamIndex(), command_line,
          {{odom::kSettingsFields, &setup.odometry}, {slam::kAsyncSlamOptionsFields, &setup.slam}}, &params_error)) {
    std::cout << params_error << std::endl;
    return EXIT_FAILURE;
  }
  setup.options = g_options.launcher;
  utils::SetImageLoadOptions(g_options.image_loading);
  odom::Settings& svo_settings = setup.odometry;
  if (!ApplyOptions(g_options, svo_settings)) {
    std::cout << "Wrong SBA settings" << std::endl;
    return 0;
  }

  // check environment
  std::string sequence_folder = Environment::GetVar(Environment::CUVSLAM_DATASETS);
  if (!IsPathEndWithSlash(sequence_folder)) sequence_folder += '/';

  if (sequence_folder.empty()) {
    std::cout << "Can't understand where is sequence folder. Check CUVSLAM_DATASETS environment variable." << std::endl;
    return 0;
  }

  if (g_options.edex.empty()) {
    std::cout << "Please provide path to folder with edex file with --edex option" << std::endl;
    return 0;
  }

  std::string edex_dir = g_options.edex;
  if (!IsPathEndWithSlash(edex_dir)) {
    edex_dir += '/';
  }
  if (g_options.use_seq_path) {
    edex_dir = sequence_folder + edex_dir;
  }
  const std::string edex_filename = g_options.edex_filename;
  const std::string out_edex_filename = "out_" + edex_filename;
  std::string full_filename = edex_dir + edex_filename;

  if (!g_options.logger_filename.empty() && g_options.use_seq_path)
    g_options.logger_filename = sequence_folder + g_options.logger_filename;

  if (!g_options.logger_filename.empty()) {
#ifdef CUVSLAM_LOG_ENABLE
    std::cout << "Create spd logger: " << g_options.logger_filename << std::endl;
    auto logger = log::CreateSpdlogLogger(g_options.logger_filename.c_str());
    log::SetLogger(logger);
#else  // !CUVSLAM_LOG_ENABLE
    std::cout << "No CUVSLAM_LOG_ENABLE definition. Flag -logger_filename will be ignored " << std::endl;
#endif
    Json::Value root;

    root["logs"]["LogFrames"] = (LogFrames::enable_ ? 1 : 0);
    root["logs"]["LogTracks2d"] = (LogTracks2d::enable_ ? 1 : 0);
    root["logs"]["LogTracks3d"] = (LogTracks3d::enable_ ? 1 : 0);
    root["logs"]["LogSba"] = (LogSba::enable_ ? 1 : 0);

    int args_count = static_cast<int>(all_args.size());
    for (int i = 0; i < args_count; i++) {
      root["args"][i] = all_args[i];
    }
    log::Json<LogRoot>(root);
  }

  ErrorCode err;

  std::cout << "Start tracking " << full_filename << " with camera " << g_options.camera_id << std::endl;

  edex::EdexFile f;
  if (!f.read(full_filename)) {
    std::cout << "Can't read edex file" << std::endl;
    return -1;
  }

  std::unique_ptr<ICameraRig> rig;
  if (g_options.repeat_type == "Shuttle") {
    rig = std::make_unique<camera_rig_edex::ShuttleCameraRigEdex>(
        std::make_unique<camera_rig_edex::CameraRigEdex>(full_filename), g_options.sequence_num_repeats);
  } else if (g_options.repeat_type == "Repeat") {
    rig = std::make_unique<camera_rig_edex::RepeatedCameraRigEdex>(
        std::make_unique<camera_rig_edex::CameraRigEdex>(full_filename), g_options.sequence_num_repeats);
  } else {
    rig = std::make_unique<camera_rig_edex::CameraRigEdex>(full_filename);
  }

  // black oscillator
  if (g_options.blackout_oscillator != 0) {
    std::cout << "Assign Blackout Oscilator Filter. Period=" << g_options.blackout_oscillator << ", duration "
              << g_options.blackout_oscillator_duration << std::endl;
    std::unique_ptr<ICameraRig> filter = std::make_unique<camera_rig_edex::BlackoutOscillatorFilter>(
        std::move(rig), g_options.blackout_oscillator, g_options.blackout_oscillator_duration);
    rig = std::move(filter);
  }

  const Isometry3T rig_from_imu = LegacyEdexImuExtrinsicToOpenCV(f.imu_.transform);
  float gyroscope_noise_density = f.imu_.gyroscope_noise_density;          // rad / (s * srqt(Hz))
  float gyroscope_random_walk = f.imu_.gyroscope_random_walk;              // rad / (s ^ 2 * srqt(Hz))
  float accelerometer_noise_density = f.imu_.accelerometer_noise_density;  // m / (s ^ 2 * srqt(Hz))
  float accelerometer_random_walk = f.imu_.accelerometer_random_walk;      // m / (s ^ 3 * srqt(Hz))
  float frequency = f.imu_.frequency;                                      // Hz

  svo_settings.imu_calibration = imu::ImuCalibration(rig_from_imu, gyroscope_noise_density, gyroscope_random_walk,
                                                     accelerometer_noise_density, accelerometer_random_walk, frequency);
  std::unique_ptr<launcher::BaseLauncher> launcher = launcher::CreateLauncher(*rig, setup);

  if (!g_options.gt_file.empty()) {
    Isometry3TVector poses_gt;
    if (edex::loadPoses(g_options.gt_file, poses_gt)) {
      launcher->updateGTPoses(poses_gt);
    } else {
      std::cout << "Warning: Could not load ground truth poses from " << g_options.gt_file << std::endl;
    }
  }

  if (g_options.use_slam) {
    launcher->SetupSlam();
  }

  const auto start = std::chrono::steady_clock::now();
  if (!(err = launcher->launch())) {
    std::cout << "Track error: " << ErrorCode::GetString(err) << std::endl;
    RERUN(cuvslam::shutdownVisualizer);
    return 0;
  }

  const auto end = std::chrono::steady_clock::now();
  const std::chrono::duration<float> elapsed_seconds = end - start;
  const float seconds = elapsed_seconds.count();
  assert(seconds != 0.f);
  const float fps = launcher->nFrames() / seconds;

  // analyse result
  const float batch_resdual = launcher->calcBatchResidual();
  size_t minVisible2DTracks;
  float averageOnlineResidual, maxFrameResidual, averageVisible2DTracks;
  FrameId maxFrameResidualFrame, minVisible2DTracksFrame;
  launcher->calcOnlineResidual(averageOnlineResidual, maxFrameResidual, maxFrameResidualFrame);
  launcher->calcVisible2DTracksStats(averageVisible2DTracks, minVisible2DTracks, minVisible2DTracksFrame);
  float average_track_sec, max_track_sec;
  FrameId max_track_frame;
  launcher->getTimers(average_track_sec, max_track_sec, max_track_frame);
  bool max_track_highlite = max_track_sec > 1 / 60.;

  log::Value<LogRoot>("batch_residual", batch_resdual);
  log::Value<LogRoot>("average_online_residual", averageOnlineResidual);
  log::Value<LogRoot>("max_frame_residual", maxFrameResidual);
  log::Value<LogRoot>("max_frame_residual_frame", static_cast<size_t>(maxFrameResidualFrame));

  log::Value<LogRoot>("average_visible_2dtracks", averageVisible2DTracks);
  log::Value<LogRoot>("min_visible_2dtracks", minVisible2DTracks);
  log::Value<LogRoot>("min_visible_2dtracks_frame", static_cast<size_t>(minVisible2DTracksFrame));

  std::cout << std::endl;
  std::cout << std::endl;
  std::cout << "batch residual = " << batch_resdual;
  std::cout << std::endl;
  std::cout << "average online residual = " << averageOnlineResidual;
  std::cout << std::endl;
  std::cout << "max frame residual = " << maxFrameResidual << " occurred in " << maxFrameResidualFrame << " frame";
  std::cout << std::endl;
  std::cout << std::endl;
  std::cout << "average visible observations number = " << averageVisible2DTracks;
  std::cout << std::endl;
  std::cout << "min visible observations number = " << minVisible2DTracks << " occured in " << minVisible2DTracksFrame
            << " frame";
  std::cout << std::endl;
  std::cout << std::endl;
  std::cout << "fps = " << fps << ", duration = " << seconds << " seconds" << std::endl;
  std::cout << "average track() duration = " << average_track_sec << "s, max track() duration = ";

  if (max_track_highlite) {
    std::cout << "\033[31m";
  }
  std::cout << max_track_sec << "s (in frame #" << max_track_frame << ")" << std::endl;
  if (max_track_highlite) {
    std::cout << "\033[0m";
  }
  std::cout << std::endl;

  {
    log::Scoped<LogRoot> stat_sc("statistic");

    std::vector<float> value = {seconds, (float)launcher->nFrames()};
    log::Value<LogRoot>("full_frame_stopwatch", value.begin(), value.end());
  }

  // write poses to KITTI format file
  const std::string poses_file = g_options.output_poses;
  if (!poses_file.empty()) {
    const auto& camera_map = launcher->cameraMap();
    Isometry3TVector poses_result;
    poses_result.reserve(camera_map.size());
    for (const auto& [frame_id, pose] : camera_map) {
      poses_result.push_back(pose);
    }
    if (!edex::writePoses(poses_file, poses_result)) {
      std::cout << "Can't write poses to " << poses_file << std::endl;
      RERUN(cuvslam::shutdownVisualizer);
      return 0;
    }
  }

  // save result
  const std::string output_edex = g_options.output_edex;
  if (output_edex.empty()) {
    std::cout << "Tip: You can set the `-output_edex` argument to store the result." << std::endl;
    RERUN(cuvslam::shutdownVisualizer);
    return 0;
  }

  std::cout << "Start saving result to " << output_edex << std::endl;

  if (!launcher->saveResultToEdex(output_edex, rig->getIntrinsic(0), g_options.filter_tracks,
                                  edex::RotationStyle::RotationMatrix)) {
    std::cout << "Can't save result." << std::endl;
    RERUN(cuvslam::shutdownVisualizer);
    return 0;
  }

  RERUN(cuvslam::shutdownVisualizer);

  return 0;
}
