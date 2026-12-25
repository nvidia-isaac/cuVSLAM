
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

#include <algorithm>
#include <chrono>
#include <experimental/iterator>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "json/json.h"

#include "camera_rig_edex/camera_rig_edex.h"
#include "camera_rig_edex/repeated_camera_rig_edex.h"
#include "camera_rig_edex/shuttle_camera_rig_edex.h"
#include "common/coordinate_system.h"
#include "common/json_to_eigen.h"
#include "common/log.h"
#include "common/stream.h"
#include "common/time.h"
#include "common/types.h"
#include "common/utils.h"
#include "cuvslam/cuvslam2.h"
#include "cuvslam/internal.h"
#include "params/command_line.h"
#include "profiler/profiler_enable.h"
#include "utils/image_loader.h"

using namespace cuvslam;

namespace {

// The options of this tool; the library's parameters come from --set, --profile and the EDEX header.
struct Options {
  int32_t verbosity = 2;
  // replay
  std::string edex;
  std::string cameras;
  int32_t start_frame = 0;
  int32_t repeat = 1;
  bool shuttle = false;
  double max_fps = 0;
  bool ignore_tracking_errors = false;
  // output
  std::string print_odom_poses;
  std::string print_slam_poses;
  std::string print_loc_poses;
  std::string print_format = "matrix";
  bool print_nan_on_failure = false;
  bool ros_frame_conversion = false;
  std::string output_map;
  std::string print_map_keyframes;
  bool print_stats = true;
  // SLAM and hinted localization
  bool enable_slam = false;
  std::string loc_input_map;
  std::string loc_input_hints;
  std::string loc_hint_ts_format = "detect";
  int32_t loc_start_frame = 0;
  int32_t loc_skip_frames = 0;
  int32_t loc_retries = 0;
  double loc_hint_noise = 0;
  bool loc_random_rot = false;
  bool localize_wait = false;
  bool localize_forever = false;
  int32_t slam_simulate_slow_map_load = 0;
  std::string slam_input_database;
  std::string slam_localize_image;
  std::string slam_localize_guess_translation;
  double slam_load_and_localize_timestamp = -1;
  int32_t slam_load_and_localize_on_frame = -1;
  // image crop, set on every camera of the rig
  int32_t border_top = 0;
  int32_t border_bottom = 0;
  int32_t border_left = 0;
  int32_t border_right = 0;
  utils::ImageLoadOptions image_loading;
};

using params::Field;

inline constexpr params::FieldInfo kOptionsFields[] = {
    Field<&Options::verbosity>("verbosity").Doc("Verbosity level"),
    Field<&Options::edex>("edex").Doc("Path to the .edex file to run on (required)"),
    Field<&Options::cameras>("cameras").Doc("Comma-separated list of cameras"),
    Field<&Options::start_frame>("start_frame").Doc("Frame to start with"),
    Field<&Options::repeat>("repeat").Doc("Number of repetitions of the dataset"),
    Field<&Options::shuttle>("shuttle").Doc("Shuttle replay forward and backward"),
    Field<&Options::max_fps>("max_fps").Doc("Throttle main loop to not exceed max_fps. 0 (default) to disable"),
    Field<&Options::ignore_tracking_errors>("ignore_tracking_errors").Doc("Don't stop on tracking errors"),
    Field<&Options::print_odom_poses>("print_odom_poses").Doc("Path to save odometry poses"),
    Field<&Options::print_slam_poses>("print_slam_poses").Doc("Path to save SLAM poses"),
    Field<&Options::print_loc_poses>("print_loc_poses").Doc("Path to save localization poses"),
    Field<&Options::print_format>("print_format").Doc("Format of output poses (matrix, tum)"),
    Field<&Options::print_nan_on_failure>("print_nan_on_failure").Doc("Print a NaN pose when the localization failed"),
    Field<&Options::ros_frame_conversion>("ros_frame_conversion").Doc("Convert input/output poses from/to ROS frame"),
    Field<&Options::output_map>("output_map").Doc("Path to output map (cuVSLAM will try to save it at the end)"),
    Field<&Options::print_map_keyframes>("print_map_keyframes").Doc("Path to save map keyframes"),
    Field<&Options::print_stats>("print_stats")
        .Doc("Print an end-of-run performance and observation summary to stdout"),
    Field<&Options::enable_slam>("enable_slam").Doc("Run SLAM: localization and mapping"),
    Field<&Options::loc_input_map>("loc_input_map").Doc("Path to input map (cuVSLAM will try to localize in it)"),
    Field<&Options::loc_input_hints>("loc_input_hints")
        .Doc("Path to hint data for localization (format: `timestamp x y z`)"),
    Field<&Options::loc_hint_ts_format>("loc_hint_ts_format")
        .Doc("Localization hint timestamp format (detect, int, float)"),
    Field<&Options::loc_start_frame>("loc_start_frame").Doc("Start frame for localization"),
    Field<&Options::loc_skip_frames>("loc_skip_frames").Doc("Number of frames to skip after previous localization"),
    Field<&Options::loc_retries>("loc_retries").Doc("Number of retries if localization fails"),
    Field<&Options::loc_hint_noise>("loc_hint_noise")
        .Doc("Introduce noise to hints (uniform, max deviation in meters)"),
    Field<&Options::loc_random_rot>("loc_random_rot").Doc("Randomize hint rotation"),
    Field<&Options::localize_wait>("localize_wait")
        .Doc("Wait for localization to finish (not the same as slam.reproduce_mode)"),
    Field<&Options::localize_forever>("localize_forever")
        .Doc("Run localization continuously (each time previous call finished)"),
    Field<&Options::slam_simulate_slow_map_load>("slam_simulate_slow_map_load")
        .Doc("Delay in ms invoked from localize start_cb (after map load begins)."),
    Field<&Options::slam_input_database>("slam_input_database")
        .Doc("Folder with SLAM map DB to localize in (LocalizeInMap)."),
    Field<&Options::slam_localize_image>("slam_localize_image")
        .Doc("Optional image path for localization cam0; if empty, use current frame."),
    Field<&Options::slam_localize_guess_translation>("slam_localize_guess_translation")
        .Doc("Guess translation only, format: \"[float, float, float]\" (identity rotation)."),
    Field<&Options::slam_load_and_localize_timestamp>("slam_load_and_localize_timestamp")
        .Doc("Timestamp in seconds for LocalizeInMap; if <=0 use current frame image timestamp."),
    Field<&Options::slam_load_and_localize_on_frame>("slam_load_and_localize_on_frame")
        .Doc("If >=0, run LocalizeInMap when edex frame_number matches."),
    Field<&Options::border_top>("border_top").Doc("top border to ignore in pixels (0 to use full frame)"),
    Field<&Options::border_bottom>("border_bottom").Doc("bottom border to ignore in pixels (0 to use full frame)"),
    Field<&Options::border_left>("border_left").Doc("left border to ignore in pixels (0 to use full frame)"),
    Field<&Options::border_right>("border_right").Doc("right border to ignore in pixels (0 to use full frame)"),
    params::Group<&Options::image_loading>("", utils::kImageLoadOptionsFields),
};
static_assert(params::FieldCount<Options>() == std::size(kOptionsFields));

constexpr char kUsage[] =
    "Usage: cuvslam_api_launcher --edex FILE [options] [--set KEY=VALUE]... [--profile FILE]...\n\n"
    "Runs odometry, and SLAM with --enable_slam, on an EDEX recording. The library parameters apply in this order: "
    "the tool's defaults odometry.sba.async=false and odometry.rgbd_settings.depth_camera_id=0, the EDEX header's "
    "\"params\" object, the profiles, then --set. --enable_slam also turns on the odometry exports SLAM needs. For "
    "example --set odometry.odometry_mode=mono.";

Options g_options;

// The value of `key` among `params`, as JSON; null if it isn't there.
Json::Value ParamJson(const std::vector<ParamValue>& params, std::string_view key) {
  for (const ParamValue& param : params) {
    if (param.key == key) {
      Json::Value value;
      Json::Reader().parse(param.value, value);
      return value;
    }
  }
  return Json::Value();
}

}  // namespace

#define VERIFY_TRACE(condition, ...) \
  if (!(condition)) {                \
    TraceError(__VA_ARGS__);         \
    return false;                    \
  }

struct Hint {
  int64_t timestamp;
  std::array<float, 3> hint;
};
namespace {

void setStreamFormat(std::ofstream& out_poses) {
  out_poses << std::fixed << std::setprecision(9)
            << PoseIOManip(g_options.print_format == "tum" ? PoseFormat::TUM : PoseFormat::MATRIX,
                           g_options.ros_frame_conversion);
}

// Accumulates per-frame timing and visible-observation counts over a tracking run and prints an
// end-of-run summary. Only receives numbers from the tracking loop; no cuVSLAM state of its own.
struct RunStats {
  size_t num_frames = 0;
  double total_track_seconds = 0.0;
  double max_track_seconds = 0.0;
  FrameId max_track_frame = 0;
  bool has_observations = false;
  size_t total_observations = 0;
  size_t min_observations = std::numeric_limits<size_t>::max();
  FrameId min_observations_frame = 0;

  // One successfully tracked frame. num_observations is empty when observation export is disabled.
  void AddFrame(double track_seconds, std::optional<size_t> num_observations, FrameId frame) {
    ++num_frames;
    total_track_seconds += track_seconds;
    if (track_seconds > max_track_seconds) {
      max_track_seconds = track_seconds;
      max_track_frame = frame;
    }
    if (num_observations.has_value()) {
      has_observations = true;
      total_observations += num_observations.value();
      if (num_observations.value() < min_observations) {
        min_observations = num_observations.value();
        min_observations_frame = frame;
      }
    }
  }
};

// total_wall_seconds is measured by the caller around the tracking loop (fps basis).
void printRunStats(std::ostream& stream, const RunStats& stats, double total_wall_seconds) {
  if (stats.num_frames == 0) {
    stream << "No frames tracked." << std::endl;
    return;
  }
  const double fps = total_wall_seconds > 0 ? static_cast<double>(stats.num_frames) / total_wall_seconds : 0.0;
  const double avg_track_seconds = stats.total_track_seconds / static_cast<double>(stats.num_frames);
  stream << "frames = " << stats.num_frames << ", duration = " << total_wall_seconds << " s, fps = " << fps << "\n";
  stream << "average track() duration = " << avg_track_seconds
         << " s, max track() duration = " << stats.max_track_seconds << " s (in frame #" << stats.max_track_frame
         << ")\n";
  if (stats.has_observations) {
    const double avg_observations =
        static_cast<double>(stats.total_observations) / static_cast<double>(stats.num_frames);
    stream << "average visible observations = " << avg_observations
           << ", min visible observations = " << stats.min_observations << " (in frame #"
           << stats.min_observations_frame << ")\n";
  } else {
    stream << "observation stats unavailable: rerun with --set odometry.enable_observations_export=true\n";
  }
  stream << std::flush;
}

template <typename T>
bool loadValues(const std::string& file_name, std::vector<std::vector<T>>& values) {
  std::ifstream file(file_name);
  VERIFY_TRACE(file.is_open(), "Unable to open file %s", file_name.c_str());

  std::string line;
  while (std::getline(file, line)) {
    std::istringstream ss(line);
    std::vector<T> vec;
    T val;
    while (ss >> val) {
      vec.push_back(val);
    }
    values.emplace_back(std::move(vec));
  }

  return true;
}

double getTimestampMultiplier(const std::vector<std::vector<double>>& values) {
  if (g_options.loc_hint_ts_format == "detect") {
    // if all timestamps are integer
    if (std::all_of(values.begin(), values.end(),
                    [](const std::vector<double>& vec) { return vec[0] == static_cast<int64_t>(vec[0]); })) {
      return 1;
    } else {
      return 1e9;
    }
  } else if (g_options.loc_hint_ts_format == "float") {
    return 1e9;
  } else if (g_options.loc_hint_ts_format == "int") {
    return 1;
  }
  TraceError("Unknown hint timestamp format %s", g_options.loc_hint_ts_format.c_str());
  return 1;
}

bool loadHints(const std::string& file_name, std::vector<Hint>& hints) {
  std::vector<std::vector<double>> values;
  if (!loadValues(file_name, values)) {
    return false;
  }
  const double mul = getTimestampMultiplier(values);
  for (auto&& vec : values) {
    VERIFY_TRACE(vec.size() == 4 || vec.size() == 8, "4/8 values per line expected (ts, x, y, z [, quaternion])");
    auto ts = static_cast<int64_t>(vec[0] * mul);
    VERIFY_TRACE(hints.empty() || ts > hints.back().timestamp, "Hints must be sorted by timestamp (%zu > %zu)", ts,
                 hints.back().timestamp);
    hints.push_back({ts, {(float)vec[1], (float)vec[2], (float)vec[3]}});
  }
  return !hints.empty();
}

Pose getHintPose(std::array<float, 3> hint, float noise, bool random_rot) {
  std::mt19937 gen(std::random_device{}());
  std::uniform_real_distribution<> dis(-noise, noise);
  for (float& v : hint) {
    v += dis(gen);
  }
  Isometry3T transform(Translation3T{hint[0], hint[1], hint[2]});
  if (random_rot) {
    transform.rotate(Matrix3T::Random());
  }
  if (g_options.ros_frame_conversion) {
    transform = kCuvslamFromRos * transform * kRosFromCuvslam;
  }
  Pose pose;
  vec<3>(pose.translation) = transform.translation();
  Eigen::Quaternionf quat(transform.linear());
  pose.rotation = {quat.x(), quat.y(), quat.z(), quat.w()};
  return pose;
}

// get the latest hint, but no later than a given frame
bool getLatestHint(const std::vector<Hint>& hints, int64_t timestamp, Hint& out) {
  auto it = std::upper_bound(hints.begin(), hints.end(), timestamp,
                             [](int64_t ts, const Hint& hint) { return ts < hint.timestamp; });
  if (it != hints.begin()) {
    out = *(--it);
    return true;
  }
  return false;
}

std::ostream& operator<<(std::ostream& stream, const Pose& pose) {
  Isometry3T iso_pose;
  iso_pose.setIdentity();
  Eigen::Quaternionf quat{pose.rotation.data()};
  iso_pose.linear() = quat.toRotationMatrix();
  iso_pose.translation() = vec<3>(pose.translation);
  return ::cuvslam::operator<<(stream, iso_pose);
}

void printTsPose(std::ostream& stream, bool is_valid, int64_t ts, const Pose& pose) {
  constexpr const float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr const Pose kNanPose = {{kNaN, kNaN, kNaN, kNaN}, {kNaN, kNaN, kNaN}};
  if (stream) {
    const auto timestamp = Timestamp(ts);
    if (is_valid) {
      stream << timestamp << " " << pose << std::endl;
    } else if (g_options.print_nan_on_failure) {
      stream << timestamp << " " << kNanPose << std::endl;
    }
  }
}

// Asynchronous response for CUVSLAM_LocalizeInExistDb()
enum class LocalizeInMapStatus { NOT_LOCALIZED, IN_PROGRESS, LOCALIZED };

struct LocalizeInMapContext {
  LocalizeInMapStatus status;
  int64_t timestamp;
  std::ofstream out_poses;
};

void localize_in_exist_db_response(const Result<Pose>& result, LocalizeInMapContext* ctx) {
  TraceDebug("LocalizeInMap sent status: %s", result.data.has_value() ? "SUCCESS" : result.error_message.data());
  printTsPose(ctx->out_poses, result.data.has_value(), ctx->timestamp,
              result.data.has_value() ? result.data.value() : Pose{});
  ctx->status = (result.data.has_value() ? LocalizeInMapStatus::LOCALIZED : LocalizeInMapStatus::NOT_LOCALIZED);
}

// Asynchronous response for SaveMap()
enum class SaveMapStatus { NOT_SAVED, IN_PROGRESS, SAVED };

void save_to_slam_db_response(bool success, SaveMapStatus* context) {
  TraceDebug("SaveMap sent status: %s", success ? "SUCCESS" : "FAILED");
  *context = (success ? SaveMapStatus::SAVED : SaveMapStatus::NOT_SAVED);
}

Rig createRig(const edex::EdexFile& edex_file, const camera_rig_edex::ICameraRigReplay* edex_rig) {
  Rig rig;
  rig.cameras.reserve(edex_rig->getCamerasNum());
  for (size_t i = 0; i < edex_rig->getCamerasNum(); i++) {
    const edex::Camera& cam = edex_file.cameras_[edex_rig->getCameraIds()[i]];

    Camera camera{};
    camera.size[0] = cam.intrinsics.resolution.x();
    camera.size[1] = cam.intrinsics.resolution.y();
    camera.principal = {cam.intrinsics.principal.x(), cam.intrinsics.principal.y()};
    camera.focal = {cam.intrinsics.focal.x(), cam.intrinsics.focal.y()};

    // Legacy EDEX files store rig extrinsics in pre-OpenCV cuVSLAM frame.
    camera.rig_from_camera = ConvertIsometryToPose(LegacyEdexIsometryToOpenCV(cam.transform));

    camera.distortion.model = camera::StringToDistortionModel(cam.intrinsics.distortion_model);
    camera.distortion.parameters = cam.intrinsics.distortion_params;
    camera.border_top = g_options.border_top;
    camera.border_bottom = g_options.border_bottom;
    camera.border_left = g_options.border_left;
    camera.border_right = g_options.border_right;

    rig.cameras.push_back(std::move(camera));
  }

  // Add IMU calibration if available
  if (!edex_file.imu_.imu_log_path_.empty()) {
    ImuCalibration imu_calib;
    imu_calib.rig_from_imu = ConvertIsometryToPose(LegacyEdexImuExtrinsicToOpenCV(edex_file.imu_.transform));
    imu_calib.gyroscope_noise_density = edex_file.imu_.gyroscope_noise_density;
    imu_calib.gyroscope_random_walk = edex_file.imu_.gyroscope_random_walk;
    imu_calib.accelerometer_noise_density = edex_file.imu_.accelerometer_noise_density;
    imu_calib.accelerometer_random_walk = edex_file.imu_.accelerometer_random_walk;
    imu_calib.frequency = edex_file.imu_.frequency;
    rig.imus.push_back(imu_calib);
  }

  return rig;
}

// Tracker-style load + LocalizeInMap on a specific edex frame (the slam_* options select the frame and paths).
bool RunSlamLoadAndLocalizeOnMatchingFrame(Slam& slam, const Slam::ImageSet& images) {
  constexpr int64_t kNsPerSecond = 1000000000LL;
  const int64_t timestamp_ns =
      g_options.slam_load_and_localize_timestamp > 0
          ? static_cast<int64_t>(g_options.slam_load_and_localize_timestamp * static_cast<double>(kNsPerSecond))
          : images[0].timestamp_ns;

  Vector3T translation = Vector3T::Zero();
  if (!g_options.slam_localize_guess_translation.empty() &&
      !ReadEigenFromString(g_options.slam_localize_guess_translation, translation)) {
    TraceError("Invalid slam_localize_guess_translation");
    return false;
  }
  Pose guess_pose;
  guess_pose.translation = {translation.x(), translation.y(), translation.z()};

  Slam::ImageSet localize_images;
  std::vector<uint8_t> loaded_pixels;
  if (!g_options.slam_localize_image.empty()) {
    utils::ImageLoaderT loader;
    VERIFY_TRACE(loader.load(g_options.slam_localize_image), "Failed to load slam_localize_image %s",
                 g_options.slam_localize_image.c_str());
    const ImageMatrix<uint8_t>& mat = loader.getImage();
    loaded_pixels.resize(static_cast<size_t>(mat.size()));
    std::copy_n(mat.data(), mat.size(), loaded_pixels.begin());
    localize_images.push_back(
        Image{{loaded_pixels.data(), static_cast<int32_t>(mat.cols()), static_cast<int32_t>(mat.rows()), 0,
               Image::Encoding::MONO, ImageData::DataType::UINT8, false},
              timestamp_ns,
              0u});
  } else {
    localize_images = images;
  }

  Slam::LocalizationSettings loc_settings{};
  loc_settings.horizontal_search_radius = 1.5f;
  loc_settings.vertical_search_radius = 0.5f;
  loc_settings.horizontal_step = 0.5f;
  loc_settings.vertical_step = 0.25f;
  loc_settings.angular_step_rads = 2 * PI / 36;

  const Slam::LocalizeStartCB start_cb = [] {
    if (g_options.slam_simulate_slow_map_load > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(g_options.slam_simulate_slow_map_load));
    }
  };

  slam.LocalizeInMap(g_options.slam_input_database, timestamp_ns, &guess_pose, localize_images, loc_settings, start_cb,
                     nullptr);
  return true;
}

bool trackEdexDataSet(const std::string& edex_name, const std::vector<ParamValue>& params,
                      const std::string& input_map_name, const std::string& output_map_name) {
  std::vector<CameraId> camera_ids{StringToIntVector<CameraId>(g_options.cameras, ',')};
  std::unique_ptr<camera_rig_edex::ICameraRigReplay> edex_rig;
  if (g_options.shuttle) {
    edex_rig = std::make_unique<camera_rig_edex::ShuttleCameraRigEdex>(
        std::make_unique<camera_rig_edex::CameraRigEdex>(edex_name, camera_ids), g_options.repeat);
  } else {
    edex_rig = std::make_unique<camera_rig_edex::RepeatedCameraRigEdex>(
        std::make_unique<camera_rig_edex::CameraRigEdex>(edex_name, camera_ids), g_options.repeat);
  }

  edex::EdexFile edex_file;
  VERIFY_TRACE(edex_file.read(edex_name), "Failed to read %s\n", edex_name.c_str());

  const ErrorCode ret = edex_rig->start();
  VERIFY_TRACE(ret == ErrorCode::S_True, "Failed to start camera rig %s\n", ret.str());

  WarmUpGPU();
  Rig rig = createRig(edex_file, edex_rig.get());
  std::unique_ptr<Odometry> odom = std::make_unique<Odometry>(rig, params);
  // The values this tool needs, as the odometry resolved them.
  const std::vector<ParamValue> odom_params = odom->GetParams();
  const std::string odometry_mode = ParamJson(odom_params, "odometry.odometry_mode").asString();
  const bool enable_observations_export = ParamJson(odom_params, "odometry.enable_observations_export").asBool();
  const bool enable_landmarks_export = ParamJson(odom_params, "odometry.enable_landmarks_export").asBool();
  std::vector<int32_t> depth_cam_ids;
  for (const Json::Value& id : ParamJson(odom_params, "odometry.multisensor_settings.depth_camera_ids")) {
    depth_cam_ids.push_back(id.asInt());
  }
  TraceMessage("Odometry tracker created");

  std::unique_ptr<Slam> slam;
  if (g_options.enable_slam) {
    slam = std::make_unique<Slam>(rig, odom->GetPrimaryCameras(), params);
    TraceMessage("SLAM created");
  }

  edex_rig->registerIMUCallback([&](const imu::ImuMeasurement& measurement) {
    if (odometry_mode != "inertial" && odometry_mode != "multisensor") {
      return;
    }
    ImuMeasurement imu_measurement;
    imu_measurement.timestamp_ns = measurement.time_ns;
    imu_measurement.linear_accelerations = {measurement.linear_acceleration.x(), measurement.linear_acceleration.y(),
                                            measurement.linear_acceleration.z()};
    imu_measurement.angular_velocities = {measurement.angular_velocity.x(), measurement.angular_velocity.y(),
                                          measurement.angular_velocity.z()};
    odom->RegisterImuMeasurement(0, imu_measurement);
  });

  VERIFY_TRACE(g_options.loc_input_map.empty() == g_options.loc_input_hints.empty(),
               "Both `loc_input_map` and `loc_input_hints` must be provided for localization");
  std::vector<Hint> hints;
  if (!g_options.loc_input_hints.empty()) {
    VERIFY_TRACE(loadHints(g_options.loc_input_hints, hints), "Failed to load localization hints from %s",
                 g_options.loc_input_hints.c_str());
  }

  std::ofstream out_odom_poses(g_options.print_odom_poses);
  std::ofstream out_slam_poses(g_options.print_slam_poses);

  LocalizeInMapContext loc_context{LocalizeInMapStatus::NOT_LOCALIZED, 0, std::ofstream(g_options.print_loc_poses)};

  setStreamFormat(out_odom_poses);
  setStreamFormat(out_slam_poses);
  setStreamFormat(loc_context.out_poses);

  if (g_options.localize_forever) {
    g_options.loc_retries = std::numeric_limits<int32_t>::max();
  }

  FrameId frame = static_cast<FrameId>(g_options.start_frame);
  edex_rig->setCurrentFrame(frame);
  FrameId next_loc_frame = g_options.loc_start_frame;
  RunStats run_stats;
  const profiler::DefaultProfiler::DomainHelper profiler_domain("Launcher");
  const auto run_start = std::chrono::steady_clock::now();
  bool success = true;
  while (true) {
    ScopedThrottler throttle(g_options.max_fps);
    Sources cur_sources;
    Sources masks_sources;
    DepthSources depth_sources;
    Metas cur_meta;
    const ErrorCode ret = edex_rig->getFrame(cur_sources, cur_meta, masks_sources, depth_sources);
    if (ret != ErrorCode::S_True) {
      VERIFY_TRACE(ret == ErrorCode::E_Bounds, "getFrame fails with error %s at frame %zu", ErrorCode::GetString(ret),
                   frame);
      // if not another error, we successfully reached last frame
      break;
    }

    std::vector<Image> images;
    std::vector<Image> masks;
    std::vector<Image> depths;
    std::vector<CameraId> frame_camera_ids;
    frame_camera_ids.reserve(cur_sources.size());
    for (CameraId cam_id = 0; cam_id < cur_sources.size(); ++cam_id) {
      if (cur_sources[cam_id].data != nullptr) {
        frame_camera_ids.push_back(cam_id);
      }
    }
    std::sort(frame_camera_ids.begin(), frame_camera_ids.end());

    for (CameraId cam_id : frame_camera_ids) {
      const auto& src = cur_sources[cam_id];
      const auto& meta = cur_meta[cam_id];
      images.emplace_back(Image{{src.data, meta.shape.width, meta.shape.height, src.pitch,
                                 static_cast<Image::Encoding>(src.image_encoding), ImageData::DataType::UINT8, false},
                                meta.timestamp,
                                static_cast<uint32_t>(cam_id)});
      if (masks_sources[cam_id].data != nullptr) {
        const auto& mask_src = masks_sources[cam_id];
        masks.emplace_back(
            Image{{mask_src.data, meta.mask_shape.width, meta.mask_shape.height, mask_src.pitch,
                   static_cast<Image::Encoding>(mask_src.image_encoding), ImageData::DataType::UINT8, false},
                  meta.timestamp,
                  static_cast<uint32_t>(cam_id)});
      }
    }
    const bool multisensor = odometry_mode == "multisensor";
    if (odometry_mode == "rgbd" || multisensor) {
      for (CameraId cam_id = 0; cam_id < depth_sources.size(); ++cam_id) {
        const auto& depth_src = depth_sources[cam_id];
        // Multisensor rejects depth for cameras that are not listed in depth_camera_ids.
        const bool depth_expected = !multisensor || std::find(depth_cam_ids.begin(), depth_cam_ids.end(),
                                                              static_cast<int32_t>(cam_id)) != depth_cam_ids.end();
        if (depth_src.data != nullptr && depth_expected) {
          const auto& meta = cur_meta[cam_id];
          const auto depth_data_type =
              depth_src.type == ImageSource::F32 ? ImageData::DataType::FLOAT32 : ImageData::DataType::UINT16;
          depths.emplace_back(Image{{depth_src.data, meta.shape.width, meta.shape.height, depth_src.pitch,
                                     Image::Encoding::MONO, depth_data_type, false},
                                    meta.timestamp,
                                    static_cast<uint32_t>(cam_id)});
        }
      }
    }

    const auto track_start = std::chrono::steady_clock::now();
    TRACE_EVENT ev_odom = profiler_domain.trace_event("Odometry::Track", 0x76B900);
    PoseEstimate pose_estimate = odom->Track(images, masks, depths);
    ev_odom.Pop();
    const double track_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - track_start).count();
    if (!pose_estimate.world_from_rig.has_value()) {
      TraceWarning("Track(): Tracking lost at frame %zu.", frame);
      if (g_options.ignore_tracking_errors) {
        continue;
      } else {
        success = false;
        break;
      }
    }
    auto odom_pose = pose_estimate.world_from_rig.value().pose;
    printTsPose(out_odom_poses, true, pose_estimate.timestamp_ns, odom_pose);

    if (slam) {
      TRACE_EVENT ev_slam = profiler_domain.trace_event("Slam::Track", 0x1E90FF);
      Odometry::State state;
      odom->GetState(state);
      slam->Track(state);
      ev_slam.Pop();
      const Pose slam_pose = slam->GetPose();
      printTsPose(out_slam_poses, true, pose_estimate.timestamp_ns, slam_pose);

      const auto frame_source = std::find_if(cur_sources.begin(), cur_sources.end(),
                                             [](const ImageSource& source) { return source.data != nullptr; });
      const size_t frame_source_index = static_cast<size_t>(std::distance(cur_sources.begin(), frame_source));
      if (g_options.slam_load_and_localize_on_frame >= 0 && !g_options.slam_input_database.empty() &&
          !cur_meta.empty() && frame_source != cur_sources.end() && frame_source_index < cur_meta.size()) {
        const auto& frame_meta = cur_meta[frame_source_index];
        if (frame_meta.frame_number == g_options.slam_load_and_localize_on_frame) {
          if (!RunSlamLoadAndLocalizeOnMatchingFrame(*slam, images)) {
            success = false;
            break;
          }
        }
      }
    }

    std::optional<size_t> num_observations;
    if (enable_observations_export) {
      // Observations for the reference camera (camera 0).
      num_observations = odom->GetLastObservations(0).size();
      TraceDebug("Exported %zu observations at frame %zu", num_observations.value(), frame);
    }
    run_stats.AddFrame(track_seconds, num_observations, frame);

    if (enable_landmarks_export) {
      std::vector<Landmark> landmarks = odom->GetLastLandmarks();
      TraceDebug("Exported %zu landmarks at frame %zu", landmarks.size(), frame);
    }

    if (!input_map_name.empty() && !hints.empty() && slam && images.size() > 0) {
      if (loc_context.status == LocalizeInMapStatus::NOT_LOCALIZED && frame >= next_loc_frame) {
        Hint hint;
        const int64_t timestamp_ns = images[0].timestamp_ns;
        if (getLatestHint(hints, timestamp_ns, hint) && g_options.loc_retries-- >= 0) {
          Pose guess_pose = getHintPose(hint.hint, g_options.loc_hint_noise, g_options.loc_random_rot);
          loc_context.status = LocalizeInMapStatus::IN_PROGRESS;
          loc_context.timestamp = timestamp_ns;

          // Default localization settings from SlamLocalizerOptions
          Slam::LocalizationSettings settings;
          settings.horizontal_search_radius = 1.5f;
          settings.vertical_search_radius = 0.5f;
          settings.horizontal_step = 0.5f;
          settings.vertical_step = 0.25f;
          settings.angular_step_rads = 2 * PI / 36;

          slam->LocalizeInMap(
              input_map_name, timestamp_ns, &guess_pose, images, settings, nullptr,
              [&loc_context](const Result<Pose>& result) { localize_in_exist_db_response(result, &loc_context); });

          while (g_options.localize_wait && loc_context.status == LocalizeInMapStatus::IN_PROGRESS) {
            // Wait for localization to complete
            // Make dummy tracking calls to allow async localization to progress
            std::vector<Image> dummy_images = images;
            for (auto&& im : dummy_images) {
              im.timestamp_ns += 1000;
            }
            TRACE_EVENT ev_odom_wait = profiler_domain.trace_event("Odometry::Track", 0x76B900);
            odom->Track(dummy_images, /*masks=*/{}, /*depths=*/{});
            ev_odom_wait.Pop();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
          }
          next_loc_frame = frame + g_options.loc_skip_frames + 1;
        }
      }

      if (g_options.localize_forever && loc_context.status == LocalizeInMapStatus::LOCALIZED) {
        // Slam can end up in a bad state, so we need to recreate tracker and slam for next localization attempt
        odom = std::make_unique<Odometry>(rig, params);
        slam = std::make_unique<Slam>(rig, odom->GetPrimaryCameras(), params);
        loc_context.status = LocalizeInMapStatus::NOT_LOCALIZED;
        next_loc_frame = frame + g_options.loc_skip_frames + 1;
      }
    }

    frame++;
  }

  if (g_options.print_stats) {
    const double total_wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
    printRunStats(std::cout, run_stats, total_wall_seconds);
  }

  if (!success) {
    return false;
  }

  while (loc_context.status == LocalizeInMapStatus::IN_PROGRESS) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }

  if (!output_map_name.empty() && slam) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    auto save_status{SaveMapStatus::IN_PROGRESS};
    TraceDebug("Calling SaveMap with %s", output_map_name.c_str());
    slam->SaveMap(output_map_name, [&save_status](bool success) { save_to_slam_db_response(success, &save_status); });
    while (save_status == SaveMapStatus::IN_PROGRESS) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    if (save_status != SaveMapStatus::SAVED) {
      // For example with slam.map_path, where SLAM writes its map in place and makes no separate copy.
      std::cout << "Failed to save the map to " << output_map_name << std::endl;
      return false;
    }

    std::vector<PoseStamped> kf_poses;
    slam->GetAllSlamPoses(kf_poses, ParamJson(slam->GetParams(), "slam.max_pose_graph_nodes").asUInt());
    std::ofstream out_kfs(g_options.print_map_keyframes);
    setStreamFormat(out_kfs);
    for (const auto& kf : kf_poses) {
      printTsPose(out_kfs, true, kf.timestamp_ns, kf.pose);
    }
  }

  return true;
}

}  // end of anonymous namespace

int main(int arg_c, char** arg_v) {
  cuvslam::params::CommandLine command_line;
  if (const std::optional<int> exit_code = cuvslam::params::ParseCommandLine(arg_c, arg_v, kUsage, kOptionsFields,
                                                                             &g_options, &command_line, GetParamHelp)) {
    return *exit_code;
  }
  if (g_options.edex.empty()) {
    std::cout << "Error: --edex is required (path to the .edex file to run on)." << std::endl;
    return EXIT_FAILURE;
  }
  utils::SetImageLoadOptions(g_options.image_loading);

  Trace::SetVerbosity(Trace::ToVerbosity(g_options.verbosity));
  SetVerbosity(g_options.verbosity);

  // Parameters: this tool's defaults, the EDEX header's "params" object, the profiles, then --set.
  ParamSources sources;
  sources.edex = g_options.edex;
  sources.profiles = command_line.profiles;
  sources.sets = command_line.sets;
  std::vector<ParamValue> params = {{"odometry.sba.async", "false"}, {"odometry.rgbd_settings.depth_camera_id", "0"}};
  try {
    const std::vector<ParamValue> resolved = ResolveParams(sources);
    params.insert(params.end(), resolved.begin(), resolved.end());
    if (g_options.enable_slam) {
      // SLAM reads the odometry's observations and landmarks, so these win over the other sources, as in Tracker.
      params.push_back({"odometry.enable_observations_export", "true"});
      params.push_back({"odometry.enable_landmarks_export", "true"});
    }
  } catch (const std::invalid_argument& e) {
    std::cout << e.what() << std::endl;
    return EXIT_FAILURE;
  }

  try {
    return trackEdexDataSet(g_options.edex, params, g_options.loc_input_map, g_options.output_map) ? 0 : 1;
  } catch (const std::invalid_argument& e) {
    // A parameter that doesn't fit the rig, such as a depth camera it doesn't have.
    std::cout << e.what() << std::endl;
    return EXIT_FAILURE;
  }
}
