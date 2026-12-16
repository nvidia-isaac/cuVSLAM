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
#include <vector>

#include "params/registry.h"
#include "params/value_set.h"

namespace cuvslam::params {

// Where parameter values come from, in the order they apply; a later source wins for the same key.
struct Sources {
  std::string edex;  // an EDEX file; its header's optional "params" object is read, without output paths
  std::string cfg;   // a dataset .cfg file; its optional top-level "params" object is read, without output paths
  std::vector<std::string> profiles;  // profile files: flat or nested JSON, applied in order
  std::vector<std::string> sets;      // "key=value" strings, applied in order after the profiles
};

// Parses a "key=value" string. The value is read by the key's type: 600, true or LK; enum names and strings need
// no quotes. Returns false and sets `error` for an unknown key or a value that doesn't parse.
bool ParseSet(const std::vector<Entry>& index, std::string_view text, std::string* key, Json::Value* value,
              std::string* error);

// Merges the sources in order. Keys are checked against the catalog, values only for their JSON syntax: the
// objects that receive them check the values. Returns false and sets `error` on the first problem.
bool Resolve(const Catalog& catalog, const Sources& sources, ValueSet* values, std::string* error);

}  // namespace cuvslam::params
