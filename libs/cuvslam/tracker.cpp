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

#include "cuvslam/cuvslam2.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "cuvslam/param_catalog.h"

namespace cuvslam {

namespace {

/// Does this mode run SLAM alongside odometry?
bool SlamEnabled(Tracker::Mode mode) {
  switch (mode) {
    case Tracker::Mode::OdometryOnlyRealtime:
    case Tracker::Mode::OdometryOnlyOffline:
      return false;
    case Tracker::Mode::OdometryWithSlamRealtime:
    case Tracker::Mode::OdometryWithSlamOffline:
      return true;
  }
  throw std::invalid_argument{"Tracker: unknown Mode"};
}

/// Does this mode give the bundle adjuster and SLAM threads of their own?
bool Realtime(Tracker::Mode mode) {
  switch (mode) {
    case Tracker::Mode::OdometryOnlyRealtime:
    case Tracker::Mode::OdometryWithSlamRealtime:
      return true;
    case Tracker::Mode::OdometryOnlyOffline:
    case Tracker::Mode::OdometryWithSlamOffline:
      return false;
  }
  throw std::invalid_argument{"Tracker: unknown Mode"};
}

/// The value `params` gives `key`, if it gives a JSON bool; the last one wins, as when the params apply.
std::optional<bool> BoolParam(const std::vector<ParamValue>& params, std::string_view key) {
  std::optional<bool> result;
  for (const auto& [param_key, value] : ToValueSet(params)) {
    if (param_key == key && value.isBool()) {
      result = value.asBool();
    }
  }
  return result;
}

/// The parameters Tracker creates its odometry and SLAM with: the values the mode sets, the caller's, and the exports
/// SLAM cannot run without. The caller's may repeat the mode's values but not contradict them.
std::vector<ParamValue> TrackerParams(Tracker::Mode mode, const std::vector<ParamValue>& params) {
  const bool background = Realtime(mode);
  const std::optional<bool> async_sba = BoolParam(params, "odometry.sba.async");
  if (async_sba.has_value() && *async_sba != background) {
    throw std::invalid_argument{
        "Tracker: mode and odometry.sba.async disagree. A realtime mode runs bundle adjustment in the background, an "
        "offline mode in the calling thread; leave odometry.sba.async out to let the mode set it."};
  }
  std::vector<ParamValue> result = {{"odometry.sba.async", background ? "true" : "false"}};
  if (SlamEnabled(mode)) {
    const std::optional<bool> sync_mode = BoolParam(params, "slam.reproduce_mode");
    if (sync_mode.has_value() && *sync_mode == background) {
      throw std::invalid_argument{
          "Tracker: mode and slam.reproduce_mode disagree. A realtime mode runs SLAM in the background, an offline "
          "mode "
          "in the calling thread; leave slam.reproduce_mode out to let the mode set it."};
    }
    if (BoolParam(params, "slam.gt_align_mode").value_or(false)) {
      throw std::invalid_argument{
          "Tracker does not support slam.gt_align_mode; use standalone Odometry and Slam instances."};
    }
    result.push_back({"slam.reproduce_mode", background ? "false" : "true"});
  }
  result.insert(result.end(), params.begin(), params.end());
  if (SlamEnabled(mode)) {
    // Last, so they win over the caller's.
    result.push_back({"odometry.enable_observations_export", "true"});
    result.push_back({"odometry.enable_landmarks_export", "true"});
  }
  return result;
}

bool IsSlamKey(const std::string& key) { return key.compare(0, 5, "slam.") == 0; }

}  // namespace

Tracker::Tracker(const Rig& rig, Mode mode, const std::vector<ParamValue>& params)
    : Tracker(rig, TrackerParams(mode, params), SlamEnabled(mode)) {}

Tracker::Tracker(const Rig& rig, const std::vector<ParamValue>& params, bool slam_enabled) : odometry_{rig, params} {
  if (slam_enabled) {
    slam_ = std::make_unique<Slam>(rig, odometry_.GetPrimaryCameras(), params);
  }
}

Tracker::TrackResult Tracker::Track(const ImageSet& images, const ImageSet& masks, const ImageSet& depths) {
  TrackResult result;
  result.odometry = odometry_.Track(images, masks, depths);

  // Odometry state is only meaningful once odometry has produced a pose, so SLAM stays untouched
  // on a lost frame and keeps its previous pose.
  if (slam_ && result.odometry.world_from_rig.has_value()) {
    Odometry::State state;
    odometry_.GetState(state);
    slam_->Track(state);
    result.slam = slam_->GetPose();
  }

  return result;
}

void Tracker::RegisterImuMeasurement(uint32_t sensor_index, const ImuMeasurement& imu) {
  odometry_.RegisterImuMeasurement(sensor_index, imu);
}

void Tracker::SetParams(const std::vector<ParamValue>& params) {
  // One key at a time, so the keys apply in the caller's order across components.
  std::string applied;
  for (const ParamValue& param : params) {
    try {
      if (slam_ && IsSlamKey(param.key)) {
        slam_->SetParams({param});
      } else {
        odometry_.SetParams({param});
      }
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(applied.empty() ? std::string(e.what())
                                                  : std::string(e.what()) + ". Applied before it:" + applied);
    }
    applied += (applied.empty() ? " " : ", ") + param.key;
  }
}

std::vector<ParamValue> Tracker::GetParams() const {
  std::vector<ParamValue> params = odometry_.GetParams();
  if (slam_) {
    const std::vector<ParamValue> slam_params = slam_->GetParams();
    params.insert(params.end(), slam_params.begin(), slam_params.end());
  }
  return params;
}

bool Tracker::IsSlamEnabled() const { return slam_ != nullptr; }

const Odometry& Tracker::GetOdometry() const { return odometry_; }

Slam& Tracker::GetSlam() {
  if (!slam_) {
    throw std::logic_error{"SLAM is not enabled"};
  }
  return *slam_;
}

const Slam& Tracker::GetSlam() const {
  if (!slam_) {
    throw std::logic_error{"SLAM is not enabled"};
  }
  return *slam_;
}

}  // namespace cuvslam
