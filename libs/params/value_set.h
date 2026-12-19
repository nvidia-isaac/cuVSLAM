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
#include <utility>
#include <vector>

#include "json/json.h"

namespace cuvslam::params {

// Keys and values, in the order they are applied. Keys are full and dotted, such as odometry.sof.num_desired_tracks.
using ValueSet = std::vector<std::pair<std::string, Json::Value>>;

// Parses JSON text. Returns false and sets `error` on a syntax error.
bool ParseJson(std::string_view text, Json::Value* value, std::string* error);

// Reads a JSON file. Returns false and sets `error` if the file can't be read or parsed.
bool ReadJsonFile(const std::string& path, Json::Value* value, std::string* error);

// Writes JSON compactly, on one line, with numbers in at most 15 significant digits, so float values read as written.
std::string WriteJson(const Json::Value& value);

// Turns flat or nested JSON into keys and values: {"odometry": {"sof": {"num_desired_tracks": 600}}} and
// {"odometry.sof.num_desired_tracks": 600} both give odometry.sof.num_desired_tracks = 600. Objects are walked;
// numbers, strings, bools and arrays are values.
bool Flatten(const Json::Value& object, ValueSet* values, std::string* error);

// Adds `layer` to `values`. A key already in `values` gets the new value in its old position; a new key goes last.
void Merge(ValueSet* values, const ValueSet& layer);

// Flat JSON with sorted keys, as profiles are written.
Json::Value ToFlatJson(const ValueSet& values);

}  // namespace cuvslam::params
