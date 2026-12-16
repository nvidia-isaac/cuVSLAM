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

// For the developer tools that build odometry from Settings directly, such as tools/tracker: the --profile, --set
// and --help-params flags, with odometry.* keys as in the public API. The keys of Odometry::Config are not here;
// each tool sets those fields from flags of its own.

#include <string>

#include "odometry/svo_config.h"
#include "params/command_line.h"
#include "params/registry.h"

namespace cuvslam::odom {

// The odometry Settings root, under the component "odometry", and its key index.
const params::Catalog& SettingsCatalog();
const params::Index& SettingsIndex();

// Applies the --profile files and the --set values of `command_line` to `settings`. Returns false and sets `error`
// at the first file, key or value that fails.
bool ApplyParams(const params::CommandLine& command_line, Settings& settings, std::string* error);

}  // namespace cuvslam::odom
