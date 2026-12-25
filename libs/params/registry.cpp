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

#include "params/registry.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

#include "common/log.h"

namespace cuvslam::params {

namespace {

void AddFields(const FieldInfo* fields, size_t count, const std::string& prefix, size_t root,
               std::vector<MemberFn>* path, std::vector<Entry>* index) {
  for (size_t i = 0; i < count; ++i) {
    const FieldInfo& field = fields[i];
    if (field.type == Type::kDerived) {
      continue;
    }
    // A group with an empty key is inline: its fields are keys of the enclosing struct.
    const std::string key =
        field.type == Type::kGroup && field.key.empty() ? prefix : prefix + "." + std::string(field.key);
    if (field.type == Type::kGroup) {
      path->push_back(field.member);
      AddFields(field.group, field.group_count, key, root, path, index);
      path->pop_back();
    } else {
      index->push_back(Entry{key, &field, root, *path});
    }
  }
}

void* Walk(const Entry& entry, void* object) {
  for (MemberFn member : entry.path) {
    object = member(object);
  }
  return object;
}

std::string_view EnumNameOf(const FieldInfo& field, int64_t value) {
  for (size_t i = 0; i < field.names_count; ++i) {
    if (field.names[i].value == value) {
      return field.names[i].name;
    }
  }
  return {};
}

std::string EnumNameList(const FieldInfo& field) {
  std::string names;
  for (size_t i = 0; i < field.names_count; ++i) {
    names += (i == 0 ? "" : ", ") + std::string(field.names[i].name);
  }
  return names;
}

// A double as short as it round-trips through float, so 0.02f reads as 0.02 rather than 0.0199999995529651.
double ShortFloat(double value) {
  char text[32];
  const auto result = std::to_chars(text, text + sizeof(text), static_cast<float>(value));
  *result.ptr = '\0';
  return std::strtod(text, nullptr);
}

std::string FormatNumber(double value) {
  char text[32];
  const auto result = std::to_chars(text, text + sizeof(text), value);
  return std::string(text, result.ptr);
}

bool CheckNumber(const FieldInfo& field, double value, std::string* error) {
  if (!std::isfinite(value)) {
    *error = "must be a finite number";
    return false;
  }
  if (value < field.type_min || value > field.type_max) {
    *error = "does not fit its type, " + std::string(TypeName(field));
    return false;
  }
  if (field.has_range && (value < field.min || value > field.max)) {
    *error = "must be in [" + FormatNumber(field.min) + ", " + FormatNumber(field.max) + "]";
    return false;
  }
  return true;
}

}  // namespace

std::vector<Entry> BuildIndex(const Catalog& catalog) {
  std::vector<Entry> index;
  for (size_t root = 0; root < catalog.size(); ++root) {
    std::vector<MemberFn> path;
    AddFields(catalog[root].fields, catalog[root].count, std::string(catalog[root].component), root, &path, &index);
  }
  std::sort(index.begin(), index.end(), [](const Entry& a, const Entry& b) { return a.key < b.key; });
  for (size_t i = 1; i < index.size(); ++i) {
    if (index[i].key == index[i - 1].key) {
      throw std::logic_error("two parameters share the key " + index[i].key);
    }
  }
  return index;
}

const Entry* FindEntry(const std::vector<Entry>& index, std::string_view key) {
  const auto it = std::lower_bound(index.begin(), index.end(), key,
                                   [](const Entry& entry, std::string_view k) { return entry.key < k; });
  if (it == index.end() || it->key != key) {
    return nullptr;
  }
  return &*it;
}

std::string_view TypeName(const FieldInfo& field) {
  switch (field.type) {
    case Type::kBool:
      return "bool";
    case Type::kInt:
    case Type::kUInt:
      return "int";
    case Type::kFloat:
      return "float";
    case Type::kEnum:
      return "enum";
    case Type::kString:
      return "string";
    case Type::kIntList:
      return "int_list";
    case Type::kGroup:
      return "group";
    case Type::kDerived:
      return "derived";
  }
  return "unknown";
}

bool ToScalar(const FieldInfo& field, const Json::Value& value, Scalar* scalar, std::string* error) {
  switch (field.type) {
    case Type::kBool:
      if (!value.isBool()) {
        *error = "must be true or false";
        return false;
      }
      scalar->b = value.asBool();
      return true;
    case Type::kInt:
      if (!value.isInt64()) {
        *error = "must be an integer";
        return false;
      }
      scalar->i = value.asInt64();
      return CheckNumber(field, static_cast<double>(scalar->i), error);
    case Type::kUInt:
      if (!value.isUInt64()) {
        *error = "must be a non-negative integer";
        return false;
      }
      scalar->u = value.asUInt64();
      return CheckNumber(field, static_cast<double>(scalar->u), error);
    case Type::kFloat:
      if (!value.isNumeric() || value.isBool()) {
        *error = "must be a number";
        return false;
      }
      scalar->f = value.asDouble();
      return CheckNumber(field, scalar->f, error);
    case Type::kEnum:
      if (value.isString()) {
        const std::string name = value.asString();
        for (size_t i = 0; i < field.names_count; ++i) {
          if (field.names[i].name == name) {
            scalar->i = field.names[i].value;
            return true;
          }
        }
      }
      *error = "must be one of " + EnumNameList(field);
      return false;
    case Type::kString:
      if (!value.isString()) {
        *error = "must be a string";
        return false;
      }
      scalar->s = value.asString();
      return true;
    case Type::kIntList:
      if (!value.isArray()) {
        *error = "must be an array of integers";
        return false;
      }
      for (const Json::Value& item : value) {
        if (!item.isInt64()) {
          *error = "must be an array of integers";
          return false;
        }
        scalar->list.push_back(item.asInt64());
      }
      return true;
    case Type::kGroup:
    case Type::kDerived:
      break;
  }
  *error = "is not a parameter";
  return false;
}

Json::Value LoadJson(const Entry& entry, const void* root_object) {
  const FieldInfo& field = *entry.field;
  const Scalar scalar = field.load(Walk(entry, const_cast<void*>(root_object)));
  switch (field.type) {
    case Type::kBool:
      return Json::Value(scalar.b);
    case Type::kInt:
      return Json::Value(static_cast<Json::Int64>(scalar.i));
    case Type::kUInt:
      return Json::Value(static_cast<Json::UInt64>(scalar.u));
    case Type::kFloat:
      return Json::Value(field.type_max <= std::numeric_limits<float>::max() ? ShortFloat(scalar.f) : scalar.f);
    case Type::kEnum: {
      const std::string_view name = EnumNameOf(field, scalar.i);
      return name.empty() ? Json::Value(static_cast<Json::Int64>(scalar.i)) : Json::Value(std::string(name));
    }
    case Type::kString:
      return Json::Value(scalar.s);
    case Type::kIntList: {
      Json::Value list(Json::arrayValue);
      for (int64_t item : scalar.list) {
        list.append(static_cast<Json::Int64>(item));
      }
      return list;
    }
    case Type::kGroup:
    case Type::kDerived:
      break;
  }
  return Json::Value();
}

Index::Index(Catalog catalog) : catalog_(std::move(catalog)), entries_(BuildIndex(catalog_)) {}

size_t Index::RootOf(const FieldInfo* fields) const {
  for (size_t root = 0; root < catalog_.size(); ++root) {
    if (catalog_[root].fields == fields) {
      return root;
    }
  }
  throw std::logic_error("the root is not in the catalog");
}

SetResult Set(const Index& index, const FieldInfo* fields, void* object, const ValueSet& values, Stage stage) {
  // Writers are rare; one lock keeps concurrent calls from interleaving their keys.
  static std::mutex writer_mutex;
  std::lock_guard<std::mutex> lock(writer_mutex);
  const size_t root = index.RootOf(fields);
  SetResult result;
  for (const auto& [key, value] : values) {
    const Entry* entry = FindEntry(index.Entries(), key);
    if (entry == nullptr) {
      result.error = key + ": unknown key";
      return result;
    }
    if (entry->root != root) {
      if (stage == Stage::kRunning) {
        result.error =
            key + ": belongs to " + std::string(index.GetCatalog()[entry->root].component) + ", not to this object";
        return result;
      }
      result.skipped.push_back(key);
      TraceDebug("Skipped parameter %s: it belongs to another component", key.c_str());
      continue;
    }
    const FieldInfo& field = *entry->field;
    if (stage == Stage::kRunning && !field.dynamic) {
      result.error = key + ": set at start; it cannot change while the object runs";
      return result;
    }
    Scalar scalar;
    std::string reason;
    if (!ToScalar(field, value, &scalar, &reason)) {
      result.error = key + ": " + reason;
      return result;
    }
    field.store(Walk(*entry, object), scalar);
    result.applied.push_back(key);
  }
  return result;
}

ValueSet Get(const Index& index, const FieldInfo* fields, const void* object, bool non_default_only) {
  const size_t root = index.RootOf(fields);
  ValueSet values;
  for (const Entry& entry : index.Entries()) {
    if (entry.root != root) {
      continue;
    }
    Json::Value value = LoadJson(entry, object);
    if (non_default_only && value == LoadJson(entry, index.GetCatalog()[root].defaults)) {
      continue;
    }
    values.emplace_back(entry.key, std::move(value));
  }
  return values;
}

std::string Describe(const SetResult& result) {
  std::string text = result.error;
  if (!result.applied.empty()) {
    text += ". Applied before it:";
    for (size_t i = 0; i < result.applied.size(); ++i) {
      text += (i == 0 ? " " : ", ") + result.applied[i];
    }
  }
  return text;
}

}  // namespace cuvslam::params
