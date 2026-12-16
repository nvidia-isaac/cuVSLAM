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

#include "cuvslam/param_catalog.h"

#include <stdexcept>
#include <string>

#include "params/resolver.h"
#include "params/schema.h"
#include "params/value_set.h"

namespace cuvslam {

const params::Index& ParamIndex() {
  static const odom::Settings kOdometryDefaults;
  static const slam::AsyncSlamOptions kSlamDefaults;
  static const params::Index kIndex(params::Catalog{
      params::MakeRoot("odometry", odom::kSettingsFields, &kOdometryDefaults),
      params::MakeRoot("slam", slam::kAsyncSlamOptionsFields, &kSlamDefaults),
  });
  return kIndex;
}

params::ValueSet ToValueSet(const std::vector<ParamValue>& params) {
  params::ValueSet values;
  values.reserve(params.size());
  for (const ParamValue& param : params) {
    Json::Value value;
    std::string error;
    if (!params::ParseJson(param.value, &value, &error)) {
      throw std::invalid_argument(param.key + ": the value is not JSON text: " + error);
    }
    values.emplace_back(param.key, std::move(value));
  }
  return values;
}

std::vector<ParamValue> ToParamValues(const params::ValueSet& values) {
  std::vector<ParamValue> params;
  params.reserve(values.size());
  for (const auto& [key, value] : values) {
    params.push_back(ParamValue{key, params::WriteJson(value)});
  }
  return params;
}

params::SetResult SetOrThrow(const params::FieldInfo* fields, void* object, const std::vector<ParamValue>& values,
                             params::Stage stage) {
  // The values apply in order, so a value that isn't JSON text stops them there: the ones before it still apply.
  params::ValueSet parsed;
  parsed.reserve(values.size());
  std::string parse_error;
  for (const ParamValue& param : values) {
    Json::Value value;
    std::string error;
    if (!params::ParseJson(param.value, &value, &error)) {
      parse_error = param.key + ": the value is not JSON text: " + error;
      break;
    }
    parsed.emplace_back(param.key, std::move(value));
  }
  params::SetResult result = params::Set(ParamIndex(), fields, object, parsed, stage);
  if (result.error.empty()) {
    result.error = parse_error;
  }
  if (!result.error.empty()) {
    // While an object is created, nothing stays applied: the object is not created.
    throw std::invalid_argument(stage == params::Stage::kRunning ? params::Describe(result) : result.error);
  }
  return result;
}

std::vector<ParamValue> ResolveParams(const ParamSources& sources) {
  params::ValueSet values;
  std::string error;
  if (!params::Resolve(ParamIndex().GetCatalog(), {sources.edex, sources.cfg, sources.profiles, sources.sets}, &values,
                       &error)) {
    throw std::invalid_argument(error);
  }
  return ToParamValues(values);
}

std::string GetParamSchema() { return params::WriteJson(params::ExportSchema(ParamIndex().GetCatalog())); }

std::string GetParamHelp(std::string_view subtree) { return params::HelpText(ParamIndex().GetCatalog(), subtree); }

}  // namespace cuvslam
