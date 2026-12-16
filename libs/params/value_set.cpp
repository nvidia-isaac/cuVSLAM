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

#include "params/value_set.h"

#include <fstream>
#include <memory>
#include <sstream>

namespace cuvslam::params {

bool ParseJson(std::string_view text, Json::Value* value, std::string* error) {
  Json::CharReaderBuilder builder;
  builder["collectComments"] = false;
  builder["failIfExtra"] = true;  // "truee" or "1 2" is a typo, not true or 1
  const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
  std::string errors;
  if (!reader->parse(text.data(), text.data() + text.size(), value, &errors)) {
    *error = "invalid JSON: " + errors;
    return false;
  }
  return true;
}

bool ReadJsonFile(const std::string& path, Json::Value* value, std::string* error) {
  std::ifstream file(path);
  if (!file) {
    *error = "cannot read " + path;
    return false;
  }
  std::stringstream text;
  text << file.rdbuf();
  if (!ParseJson(text.str(), value, error)) {
    *error = path + ": " + *error;
    return false;
  }
  return true;
}

std::string WriteJson(const Json::Value& value) {
  Json::StreamWriterBuilder builder;
  builder["indentation"] = "";
  builder["commentStyle"] = "None";
  // 15 significant digits: a float value reads back as written, 0.68 rather than 0.68000000000000005.
  builder["precision"] = 15;
  builder["precisionType"] = "significant";
  return Json::writeString(builder, value);
}

namespace {

bool FlattenInto(const Json::Value& object, const std::string& prefix, ValueSet* values, std::string* error) {
  for (const std::string& name : object.getMemberNames()) {
    const std::string key = prefix.empty() ? name : prefix + "." + name;
    const Json::Value& value = object[name];
    if (value.isObject()) {
      if (!FlattenInto(value, key, values, error)) {
        return false;
      }
    } else if (value.isNull()) {
      *error = key + ": null is not a value";
      return false;
    } else {
      values->emplace_back(key, value);
    }
  }
  return true;
}

}  // namespace

bool Flatten(const Json::Value& object, ValueSet* values, std::string* error) {
  if (!object.isObject()) {
    *error = "parameters must be a JSON object";
    return false;
  }
  return FlattenInto(object, "", values, error);
}

void Merge(ValueSet* values, const ValueSet& layer) {
  for (const auto& [key, value] : layer) {
    bool found = false;
    for (auto& existing : *values) {
      if (existing.first == key) {
        existing.second = value;
        found = true;
        break;
      }
    }
    if (!found) {
      values->emplace_back(key, value);
    }
  }
}

Json::Value ToFlatJson(const ValueSet& values) {
  Json::Value object(Json::objectValue);
  for (const auto& [key, value] : values) {
    object[key] = value;
  }
  return object;
}

}  // namespace cuvslam::params
