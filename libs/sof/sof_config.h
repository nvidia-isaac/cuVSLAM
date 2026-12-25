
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

#include <optional>
#include <vector>

#include "camera/frustum_intersection_graph.h"
#include "params/field.h"
#include "params/param.h"

#include "sof/selector_stereo.h"
#include "sof/sof.h"

namespace cuvslam::sof {

struct Settings {
  // number of tracks for left selection; dynamic, read once per frame
  params::Param<int32_t> num_desired_tracks = 450;

  // left camera border to ignore in pixels
  int32_t border_top = 0;
  int32_t border_bottom = 0;
  int32_t border_left = 0;
  int32_t border_right = 0;

  // image preprocessor
  bool box3_prefilter = false;

  bool ransac_filter = false;

  TrackerType tracker = TrackerType::LK;

  // left-to-right tracking along the horizontal line, between rectified cameras
  bool rectified_stereo_camera = false;

  // Depth range (meters) sampled along the epipolar curve when generating LK initial guesses for
  // left-to-right (L2R) tracking. Used wherever MultiSOF tracks between overlapping camera pairs;
  // ignored by MonoSOF, which has no L2R stage.
  // Any negative value (e.g. -1) auto-detects from the pair baseline. See
  // `odometry.sof.min_depth` in the public API for the auto-detection anchors.
  float min_depth = -1.f;
  float max_depth = -1.f;

  SelectorStereoSettings feature_selection_settings;

  camera::MulticameraMode multicam_mode = camera::MulticameraMode::Precision;
  camera::MulticamManualSetup multicam_setup;
};

inline constexpr params::EnumName kTrackerTypeNames[] = {
    {"lk", static_cast<int64_t>(TrackerType::LK)},
    {"klt", static_cast<int64_t>(TrackerType::KLT)},
    {"lk_horizontal", static_cast<int64_t>(TrackerType::LKHorizontal)},
    {"klt_horizontal", static_cast<int64_t>(TrackerType::KLTHorizontal)},
};

inline constexpr params::EnumName kMulticameraModeNames[] = {
    {"performance", static_cast<int64_t>(camera::MulticameraMode::Performance)},
    {"precision", static_cast<int64_t>(camera::MulticameraMode::Precision)},
    {"moderate", static_cast<int64_t>(camera::MulticameraMode::Moderate)},
};

inline constexpr params::FieldInfo kSettingsFields[] = {
    params::Field<&Settings::num_desired_tracks>("num_desired_tracks")
        .Range(0, 100000)
        .Recommended(200, 1000)
        .Tier(params::Tier::kFineTunable)
        .Effect("More tracks: more robust, slower.")
        .Doc("Feature tracks kept alive in each primary camera."),
    params::Derived<&Settings::border_top>("The rig camera's border_top."),
    params::Derived<&Settings::border_bottom>("The rig camera's border_bottom."),
    params::Derived<&Settings::border_left>("The rig camera's border_left."),
    params::Derived<&Settings::border_right>("The rig camera's border_right."),
    params::Field<&Settings::box3_prefilter>("box3_prefilter")
        .Tier(params::Tier::kPublic)
        .Doc("Denoises the images; off if they already passed a denoising filter."),
    params::Field<&Settings::ransac_filter>("ransac_filter")
        .Tier(params::Tier::kFineTunable)
        .Doc("Rejects tracks that disagree with a RANSAC motion estimate."),
    params::Field<&Settings::tracker>("tracker")
        .Names(kTrackerTypeNames)
        .Tier(params::Tier::kDeveloper)
        .Doc("Feature tracker between frames."),
    params::Field<&Settings::rectified_stereo_camera>("rectified_stereo_camera")
        .Tier(params::Tier::kPublic)
        .Doc("Tracks along the horizontal line between rectified cameras."),
    params::Field<&Settings::min_depth>("min_depth")
        .Unit("m")
        .Tier(params::Tier::kPublic)
        .Doc("Nearest depth searched when tracking between cameras; negative selects it from the baseline."),
    params::Field<&Settings::max_depth>("max_depth")
        .Unit("m")
        .Tier(params::Tier::kPublic)
        .Doc("Farthest depth searched when tracking between cameras; negative selects it from the baseline."),
    params::Group<&Settings::feature_selection_settings>("feature_selection", kSelectorStereoSettingsFields),
    params::Field<&Settings::multicam_mode>("multicam_mode")
        .Names(kMulticameraModeNames)
        .Tier(params::Tier::kPublic)
        .Doc("Which cameras are primary cameras."),
    params::Derived<&Settings::multicam_setup>("Not set through parameters."),
};
static_assert(params::FieldCount<Settings>() == std::size(kSettingsFields));

// The tracker between the cameras of a stereo pair.
inline TrackerType LeftToRightTracker(const Settings& settings) {
  return settings.rectified_stereo_camera ? TrackerType::LKHorizontal : TrackerType::LK;
}

void OverrideMulticameraSettings(Settings& settings, const std::optional<camera::MulticameraMode>& multicam_mode,
                                 const camera::MulticamManualSetup& multicam_setup);

}  // namespace cuvslam::sof

// Included after Settings is fully defined to break the circular dependency
// with sof_mono_interface.h (which uses Settings in its function signatures).
#include "sof/sof_mono_interface.h"
