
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

#include <cstdint>
#include <string>
#include <vector>

#include "camera/frustum_intersection_graph.h"
#include "common/imu_calibration.h"
#include "params/field.h"
#include "params/param.h"
#include "pipelines/inertial_pnp.h"
#include "pipelines/tracker_state_machine.h"
#include "pnp/multicam_pnp.h"
#include "sba/sba_config.h"
#include "sof/sof_config.h"
#ifdef USE_CUDA
#include "pnp/visual_icp.h"
#endif

namespace cuvslam::odom {

// Both fields are dynamic and read once per frame.
struct KeyFrameSettings {
  // The current frame becomes keyframe if the percent of survivor tracks
  // from the last keyframe is less than this value
  params::Param<float> survivor_from_last = 41.f;

  // maximum timedelta between consecutive keyframes in seconds
  params::Param<int64_t> max_timedelta_between_kfs_s = 60;
};

inline constexpr params::FieldInfo kKeyFrameSettingsFields[] = {
    params::Field<&KeyFrameSettings::survivor_from_last>("survivor_from_last")
        .Range(0, 100)
        .Recommended(30, 60)
        .Unit("%")
        .Tier(params::Tier::kFineTunable)
        .Effect("Higher: more keyframes, more SBA work.")
        .Doc("A frame becomes a keyframe when fewer than this percent of the tracks from the last keyframe survive."),
    params::Field<&KeyFrameSettings::max_timedelta_between_kfs_s>("max_timedelta_between_kfs_s")
        .Range(0, 1e12)
        .Unit("s")
        .Tier(params::Tier::kFineTunable)
        .Doc("Longest time between two keyframes."),
};
static_assert(params::FieldCount<KeyFrameSettings>() == std::size(kKeyFrameSettingsFields));

// Configuration of the available sensor set for MultisensorOdometry.
//
// MultisensorOdometry tracks cameras (grayscale or RGB), each with or without depth, plus a
// single optional IMU. The minimum rig has at least one depth camera or one camera pair with
// overlapping fields of view; a single camera without depth, or cameras without depth that
// do not overlap, are rejected. Any valid visual configuration may additionally include one IMU.
// Construction-time fields here describe which inputs the solver should expect.
struct MultisensorSettings {
  // True if a single IMU is part of the rig and IMU measurements will be supplied via
  // add_imu_measurement(). When true, sba_settings.mode must be InertialCPU or
  // InertialGPU; the launcher and public API enforce this automatically. Default: false.
  bool with_imu = false;

  // Camera ids that provide depth measurements. Empty = no depth (needs an overlapping camera pair).
  // Each listed camera will deliver a depth image alongside its image at track() time; any
  // camera not in this list is tracked from its image only. Mixed rigs (some cameras with depth,
  // some without) are supported by listing only the depth-capable cameras here.
  std::vector<int32_t> depth_camera_ids;

  // Scale factor for depth measurements (denominator to convert raw depth values to meters).
  // Applied uniformly across all depth cameras. Used only when depth_camera_ids is non-empty.
  // Default: 1.0.
  float depth_scale_factor = 1.f;

  // Allow stereo 2D tracking between depth-aligned cameras and other cameras.
  // Used only when depth_camera_ids is non-empty. Default: true (multisensor mode benefits
  // from cross-camera 2D tracks; matches the public API default).
  bool enable_depth_stereo_tracking = true;
};

inline constexpr params::FieldInfo kMultisensorSettingsFields[] = {
    params::Derived<&MultisensorSettings::with_imu>("True when the rig has an IMU."),
    params::Field<&MultisensorSettings::depth_camera_ids>("depth_camera_ids")
        .Tier(params::Tier::kPublic)
        .Doc("Cameras that supply depth images in Multisensor mode; empty needs a camera pair that overlaps."),
    params::Field<&MultisensorSettings::depth_scale_factor>("depth_scale_factor")
        .Tier(params::Tier::kPublic)
        .Doc("Raw depth divided by this value is meters."),
    params::Field<&MultisensorSettings::enable_depth_stereo_tracking>("enable_depth_stereo_tracking")
        .Tier(params::Tier::kPublic)
        .Doc("Tracks between the depth cameras and the other cameras."),
};
static_assert(params::FieldCount<MultisensorSettings>() == std::size(kMultisensorSettingsFields));

// The depth camera of RGBD mode.
struct RGBDSettings {
  // Raw depth divided by this value is meters, for example 5000 for TUM RGB-D 16-bit PNG and 1 for float meters.
  float depth_scale_factor = 1.f;
  // The camera the depth image is pixel-aligned with.
  int32_t depth_camera_id = -1;
  // Allow stereo 2D tracking between the depth camera and the other cameras.
  bool enable_depth_stereo_tracking = false;
};

inline constexpr params::FieldInfo kRGBDSettingsFields[] = {
    params::Field<&RGBDSettings::depth_scale_factor>("depth_scale_factor")
        .Tier(params::Tier::kPublic)
        .Doc("Raw depth divided by this value is meters."),
    params::Field<&RGBDSettings::depth_camera_id>("depth_camera_id")
        .Tier(params::Tier::kPublic)
        .Doc("The camera the depth image is aligned with."),
    params::Field<&RGBDSettings::enable_depth_stereo_tracking>("enable_depth_stereo_tracking")
        .Tier(params::Tier::kPublic)
        .Doc("Tracks between the depth camera and the other cameras."),
};
static_assert(params::FieldCount<RGBDSettings>() == std::size(kRGBDSettingsFields));

// What data odometry expects and how it uses it.
enum class OdometryMode : uint8_t { Multicamera, Inertial, RGBD, Mono, Multisensor };

inline constexpr params::EnumName kOdometryModeNames[] = {
    {"multicamera", static_cast<int64_t>(OdometryMode::Multicamera)},
    {"inertial", static_cast<int64_t>(OdometryMode::Inertial)},
    {"rgbd", static_cast<int64_t>(OdometryMode::RGBD)},
    {"mono", static_cast<int64_t>(OdometryMode::Mono)},
    {"multisensor", static_cast<int64_t>(OdometryMode::Multisensor)},
};

// Every value of one odometry, in one place: Odometry owns it, fills it from params, and the odometry components keep
// a const reference and read it. It can't be copied, so no component holds a stale copy of a dynamic value.
struct Settings {
  OdometryMode odometry_mode = OdometryMode::Multicamera;
#ifdef USE_CUDA
  bool use_gpu = true;
#else
  bool use_gpu = false;
#endif
  sba::Settings sba_settings;
  sof::Settings sof_settings;
  cuvslam::imu::ImuCalibration imu_calibration;
  KeyFrameSettings kf_settings;
  pipelines::StateMachineSettings sm_settings;
  MultisensorSettings multisensor_settings;
  RGBDSettings rgbd_settings;
  bool verbose = false;
  bool use_prediction = true;  // predicts the pose from the previous motion
  bool enable_observations_export = false;
  bool enable_landmarks_export = false;
  bool enable_final_landmarks_export = false;
  float max_frame_delta_s = 1.f;
  std::string debug_dump_directory;
  bool debug_imu_mode = false;
  pnp::PNPSettings vo_pnp;
  pnp::PNPSettings inertial_stereo_pnp = pnp::PNPSettings::InertialSettings();
  pipelines::InertialPnPSettings imu_pnp;
#ifdef USE_CUDA
  pnp::ICPSettings icp;
#endif
};

inline constexpr params::FieldInfo kSettingsFields[] = {
    params::Field<&Settings::odometry_mode>("odometry_mode")
        .Names(kOdometryModeNames)
        .Tier(params::Tier::kPublic)
        .Doc("What data odometry expects and how it uses it."),
    params::Field<&Settings::use_gpu>("use_gpu")
        .Tier(params::Tier::kPublic)
        .Doc("Tracks on the GPU; needs a CUDA build."),
    params::Group<&Settings::sba_settings>("sba", sba::kSettingsFields),
    params::Group<&Settings::sof_settings>("sof", sof::kSettingsFields),
    params::Derived<&Settings::imu_calibration>("The rig's IMU."),
    params::Group<&Settings::kf_settings>("kf", kKeyFrameSettingsFields),
    params::Group<&Settings::sm_settings>("sm", pipelines::kStateMachineSettingsFields),
    params::Group<&Settings::multisensor_settings>("multisensor_settings", kMultisensorSettingsFields),
    params::Group<&Settings::rgbd_settings>("rgbd_settings", kRGBDSettingsFields),
    params::Derived<&Settings::verbose>("cuvslam::SetVerbosity()."),
    params::Field<&Settings::use_prediction>("use_prediction")
        .Tier(params::Tier::kPublic)
        .Doc("Predicts the pose from the previous motion."),
    params::Field<&Settings::enable_observations_export>("enable_observations_export")
        .Tier(params::Tier::kPublic)
        .Doc("Enables GetLastObservations()."),
    params::Field<&Settings::enable_landmarks_export>("enable_landmarks_export")
        .Tier(params::Tier::kPublic)
        .Doc("Enables GetLastLandmarks()."),
    params::Field<&Settings::enable_final_landmarks_export>("enable_final_landmarks_export")
        .Tier(params::Tier::kPublic)
        .Doc("Enables GetFinalLandmarks(); also enables the observation and landmark export."),
    params::Field<&Settings::max_frame_delta_s>("max_frame_delta_s")
        .Range(0, 1e6)
        .Unit("s")
        .Tier(params::Tier::kPublic)
        .Doc("A longer time between frames logs a warning."),
    params::Field<&Settings::debug_dump_directory>("debug_dump_directory")
        .OutputPath()
        .Tier(params::Tier::kDeveloper)
        .Doc("Dumps the input data and the parameters there in EDEX format, replacing the directory."),
    params::Field<&Settings::debug_imu_mode>("debug_imu_mode")
        .Tier(params::Tier::kDeveloper)
        .Doc("Integrates the IMU only, without visual tracking."),
    params::Group<&Settings::vo_pnp>("vo_pnp", pnp::kPNPSettingsFields),
    params::Group<&Settings::inertial_stereo_pnp>("inertial_stereo_pnp", pnp::kPNPSettingsFields),
    params::Group<&Settings::imu_pnp>("imu_pnp", pipelines::kInertialPnPSettingsFields),
#ifdef USE_CUDA
    params::Group<&Settings::icp>("icp", pnp::kICPSettingsFields),
#endif
};
static_assert(params::FieldCount<Settings>() == std::size(kSettingsFields));

}  // namespace cuvslam::odom
