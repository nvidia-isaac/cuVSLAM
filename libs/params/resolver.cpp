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

#include "params/resolver.h"

namespace cuvslam::params {

namespace {

// Reads the "params" object of a JSON file. `edex` files are arrays whose first element is the header.
bool ReadParamsSection(const std::string& path, bool edex, ValueSet* values, std::string* error) {
  Json::Value root;
  if (!ReadJsonFile(path, &root, error)) {
    return false;
  }
  const Json::Value* holder = &root;
  if (edex) {
    if (!root.isArray() || root.empty() || !root[0].isObject()) {
      *error = path + ": an EDEX file must be a JSON array whose first element is the header";
      return false;
    }
    holder = &root[0];
  } else if (!root.isObject()) {
    *error = path + ": must be a JSON object";
    return false;
  }
  if (!holder->isMember("params")) {
    return true;
  }
  if (!Flatten((*holder)["params"], values, error)) {
    *error = path + ": params: " + *error;
    return false;
  }
  return true;
}

bool CheckKeys(const std::vector<Entry>& index, const ValueSet& values, const std::string& source, std::string* error) {
  for (const auto& [key, value] : values) {
    if (FindEntry(index, key) == nullptr) {
      *error = source + ": " + key + ": unknown key";
      return false;
    }
  }
  return true;
}

// A dataset file describes its data; where cuVSLAM writes, and what it deletes there, is the caller's choice.
bool CheckDatasetKeys(const std::vector<Entry>& index, const ValueSet& values, const std::string& source,
                      std::string* error) {
  if (!CheckKeys(index, values, source, error)) {
    return false;
  }
  for (const auto& [key, value] : values) {
    if (FindEntry(index, key)->field->output_path) {
      *error = source + ": " + key + ": names an output location, which a dataset file cannot set; use --set";
      return false;
    }
  }
  return true;
}

}  // namespace

bool ParseSet(const std::vector<Entry>& index, std::string_view text, std::string* key, Json::Value* value,
              std::string* error) {
  const size_t equals = text.find('=');
  if (equals == std::string_view::npos || equals == 0) {
    *error = "--set " + std::string(text) + ": expected key=value";
    return false;
  }
  *key = std::string(text.substr(0, equals));
  const std::string_view raw = text.substr(equals + 1);
  const Entry* entry = FindEntry(index, *key);
  if (entry == nullptr) {
    *error = "--set " + *key + ": unknown key";
    return false;
  }
  const Type type = entry->field->type;
  if (type == Type::kString || type == Type::kEnum) {
    *value = Json::Value(std::string(raw));
    return true;
  }
  if (!ParseJson(raw, value, error)) {
    *error = "--set " + *key + ": " + *error;
    return false;
  }
  return true;
}

bool Resolve(const Catalog& catalog, const Sources& sources, ValueSet* values, std::string* error) {
  const std::vector<Entry> index = BuildIndex(catalog);
  ValueSet merged;
  if (!sources.edex.empty()) {
    ValueSet layer;
    if (!ReadParamsSection(sources.edex, true, &layer, error) || !CheckDatasetKeys(index, layer, sources.edex, error)) {
      return false;
    }
    Merge(&merged, layer);
  }
  if (!sources.cfg.empty()) {
    ValueSet layer;
    if (!ReadParamsSection(sources.cfg, false, &layer, error) || !CheckDatasetKeys(index, layer, sources.cfg, error)) {
      return false;
    }
    Merge(&merged, layer);
  }
  for (const std::string& profile : sources.profiles) {
    Json::Value root;
    ValueSet layer;
    if (!ReadJsonFile(profile, &root, error)) {
      return false;
    }
    if (!Flatten(root, &layer, error)) {
      *error = profile + ": " + *error;
      return false;
    }
    if (!CheckKeys(index, layer, profile, error)) {
      return false;
    }
    Merge(&merged, layer);
  }
  for (const std::string& set : sources.sets) {
    std::string key;
    Json::Value value;
    if (!ParseSet(index, set, &key, &value, error)) {
      return false;
    }
    Merge(&merged, ValueSet{{key, value}});
  }
  *values = std::move(merged);
  return true;
}

}  // namespace cuvslam::params
