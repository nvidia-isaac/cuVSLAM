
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

#include "params/field.h"
#include "params/param.h"

namespace cuvslam::sba {

enum Mode { Disabled, OriginalCPU, OriginalGPU, InertialCPU, InertialGPU };

// The dynamic fields are read once per SBA run, so a change applies from the next run.
struct Settings {
  bool async = true;

  // number of key frames in new SBA
  params::Param<int32_t> num_sba_frames = 7;

  // number of key frames in Inertial SBA
  params::Param<int32_t> num_inertial_sba_frames = 10;

  // number of fixed key frames in SBA
  params::Param<int32_t> num_fixed_sba_frames = 3;

  int32_t num_inertial_fixed_sba_frames = 1;

  // maximum number of iterations for new SBA
  params::Param<int32_t> num_sba_iterations = 7;

  // robustifier scale in new SBA
  params::Param<float> robustifier_scale = 0.5f;

  Mode mode = OriginalCPU;

  params::Param<bool> use_sba_winsorizer = false;
};

inline constexpr params::FieldInfo kSettingsFields[] = {
    params::Field<&Settings::async>("async")
        .Tier(params::Tier::kPublic)
        .Doc("Runs bundle adjustment on a background thread."),
    params::Field<&Settings::num_sba_frames>("num_sba_frames")
        .Range(1, 1000)
        .Tier(params::Tier::kFineTunable)
        .Doc("Number of recent keyframes in visual SBA."),
    params::Field<&Settings::num_inertial_sba_frames>("num_inertial_sba_frames")
        .Range(1, 1000)
        .Tier(params::Tier::kFineTunable)
        .Doc("Number of recent keyframes in inertial SBA."),
    params::Field<&Settings::num_fixed_sba_frames>("num_fixed_sba_frames")
        .Range(0, 1000)
        .Tier(params::Tier::kFineTunable)
        .Doc("Number of fixed keyframes in visual SBA."),
    params::Field<&Settings::num_inertial_fixed_sba_frames>("num_inertial_fixed_sba_frames")
        .Range(0, 1000)
        .Tier(params::Tier::kFineTunable)
        .Doc("Number of fixed keyframes in inertial SBA."),
    params::Field<&Settings::num_sba_iterations>("num_sba_iterations")
        .Range(0, 1000)
        .Tier(params::Tier::kFineTunable)
        .Doc("Maximum number of SBA solver iterations."),
    params::Field<&Settings::robustifier_scale>("robustifier_scale")
        .Range(1e-3, 1e3)
        .Tier(params::Tier::kFineTunable)
        .Doc("Robust loss scale in visual SBA."),
    params::Derived<&Settings::mode>("From odometry.odometry_mode and odometry.use_gpu."),
    params::Field<&Settings::use_sba_winsorizer>("use_sba_winsorizer")
        .Tier(params::Tier::kFineTunable)
        .Doc("Runs a second SBA pass with residual outliers winsorized."),
};
static_assert(params::FieldCount<Settings>() == std::size(kSettingsFields));

// GPU bundlers exist only in CUDA builds; there a GPU mode is replaced by the CPU bundler of the same kind.
inline Mode SupportedMode(Mode mode) {
#ifndef USE_CUDA
  if (mode == OriginalGPU) {
    return OriginalCPU;
  }
  if (mode == InertialGPU) {
    return InertialCPU;
  }
#endif
  return mode;
}

inline Mode SelectMode(bool inertial, bool use_gpu) {
  if (inertial) {
    return SupportedMode(use_gpu ? InertialGPU : InertialCPU);
  }
  return SupportedMode(use_gpu ? OriginalGPU : OriginalCPU);
}

}  // namespace cuvslam::sba
