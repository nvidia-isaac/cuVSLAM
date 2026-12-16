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

// The parameters of the public API: every root of every component, and the helpers the objects use to apply them.
// Each component has one settings struct that holds all its values: odometry.* live in odom::Settings, slam.* in
// slam::AsyncSlamOptions.

#include <vector>

#include "cuvslam/cuvslam2.h"
#include "odometry/svo_config.h"
#include "params/field.h"
#include "params/registry.h"
#include "slam/async_slam/async_slam.h"

namespace cuvslam {

// Every key of every component, built once.
const params::Index& ParamIndex();

// Parses the JSON text of each value. Throws std::invalid_argument naming the key whose value isn't JSON.
params::ValueSet ToValueSet(const std::vector<ParamValue>& params);

// Writes each value as JSON text.
std::vector<ParamValue> ToParamValues(const params::ValueSet& values);

// Stores `values` into `object`, the settings struct whose table is `fields`. Throws std::invalid_argument at the first
// key that fails; while running, the message also names the keys applied before it.
params::SetResult SetOrThrow(const params::FieldInfo* fields, void* object, const std::vector<ParamValue>& values,
                             params::Stage stage);

}  // namespace cuvslam
