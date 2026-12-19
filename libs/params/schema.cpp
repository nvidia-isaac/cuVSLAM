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

#include "params/schema.h"

#include <sstream>

namespace cuvslam::params {

namespace {

std::string_view TierName(Tier tier) {
  switch (tier) {
    case Tier::kPublic:
      return "public";
    case Tier::kFineTunable:
      return "fine_tunable";
    case Tier::kDeveloper:
      return "developer";
  }
  return "developer";
}

// A bound as JSON: an integer for integer fields, so their schema reads 50 rather than 50.0.
Json::Value Bound(const FieldInfo& field, double value) {
  if (field.type == Type::kInt) {
    return Json::Value(static_cast<Json::Int64>(value));
  }
  if (field.type == Type::kUInt) {
    return Json::Value(static_cast<Json::UInt64>(value));
  }
  return Json::Value(value);
}

}  // namespace

Json::Value ExportSchema(const Catalog& catalog) {
  Json::Value schema(Json::objectValue);
  for (const Entry& entry : BuildIndex(catalog)) {
    const FieldInfo& field = *entry.field;
    Json::Value info(Json::objectValue);
    info["type"] = std::string(TypeName(field));
    info["default"] = LoadJson(entry, catalog[entry.root].defaults);
    if (field.has_range) {
      info["min"] = Bound(field, field.min);
      info["max"] = Bound(field, field.max);
    } else if (field.type == Type::kUInt) {
      info["min"] = Json::Value(0);
    }
    if (field.has_recommended) {
      info["recommended"].append(Bound(field, field.recommended_min));
      info["recommended"].append(Bound(field, field.recommended_max));
    }
    if (field.type == Type::kEnum) {
      Json::Value values(Json::arrayValue);
      for (size_t i = 0; i < field.names_count; ++i) {
        values.append(std::string(field.names[i].name));
      }
      info["values"] = values;
    }
    if (!field.unit.empty()) {
      info["unit"] = std::string(field.unit);
    }
    if (!field.effect.empty()) {
      info["effect"] = std::string(field.effect);
    }
    info["tier"] = std::string(TierName(field.tier));
    info["dynamic"] = field.dynamic;
    info["doc"] = std::string(field.doc);
    schema[entry.key] = info;
  }
  return schema;
}

std::string HelpText(const Catalog& catalog, std::string_view subtree) {
  const Json::Value schema = ExportSchema(catalog);
  std::ostringstream text;
  for (const std::string& key : schema.getMemberNames()) {
    if (key.compare(0, subtree.size(), subtree) != 0) {
      continue;
    }
    const Json::Value& info = schema[key];
    text << key << " (" << info["type"].asString() << ", default " << WriteJson(info["default"]);
    if (info.isMember("min") && info.isMember("max")) {
      text << ", range [" << WriteJson(info["min"]) << ", " << WriteJson(info["max"]) << "]";
    }
    if (info.isMember("values")) {
      text << ", one of " << WriteJson(info["values"]);
    }
    text << ", " << info["tier"].asString() << (info["dynamic"].asBool() ? ", dynamic" : ", set at start") << ")\n";
    if (!info["doc"].asString().empty()) {
      text << "    " << info["doc"].asString() << "\n";
    }
  }
  return text.str();
}

}  // namespace cuvslam::params
