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

#include <string>
#include <string_view>

#include "json/json.h"

#include "params/registry.h"

namespace cuvslam::params {

// Every parameter of the catalog as plain JSON, keyed by its full key:
//   {"odometry.sof.num_desired_tracks": {"type": "int", "default": 450, "min": 50, "max": 2000,
//     "recommended": [200, 1000], "tier": "public", "dynamic": true, "doc": "..."}, ...}
// Optional fields appear only when set: "min", "max", "recommended", "unit", "effect", and "values" for enums.
Json::Value ExportSchema(const Catalog& catalog);

// The parameters whose keys start with `subtree`, as text for --help-params.
std::string HelpText(const Catalog& catalog, std::string_view subtree);

}  // namespace cuvslam::params
