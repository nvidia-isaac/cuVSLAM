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

#include "json/json.h"

#include "params/field.h"
#include "params/value_set.h"

namespace cuvslam::params {

// One struct whose fields are parameters, and the component that owns its keys. A component, such as odometry,
// may have several roots; every key of a root starts with the component's name.
struct Root {
  std::string_view component;  // the first segment of every key: "odometry", "slam"
  const FieldInfo* fields;
  size_t count;
  const void* defaults;  // a default-constructed object of the root's type
};

template <size_t N>
Root MakeRoot(std::string_view component, const FieldInfo (&fields)[N], const void* defaults) {
  return Root{component, fields, N, defaults};
}

// Every root that exists. Each object checks every key against all of them, so a misspelled key of any
// component is caught, even one no object of this process owns.
using Catalog = std::vector<Root>;

// One parameter of the catalog, with its full key.
struct Entry {
  std::string key;
  const FieldInfo* field = nullptr;
  size_t root = 0;
  std::vector<MemberFn> path;  // the groups from the root object down to the field's struct
};

// All parameters of a catalog, sorted by key. Throws std::logic_error if two parameters share a key.
std::vector<Entry> BuildIndex(const Catalog& catalog);

// Finds a key in an index from BuildIndex, or returns nullptr.
const Entry* FindEntry(const std::vector<Entry>& index, std::string_view key);

// The value of `entry` in `root_object`, as JSON.
Json::Value LoadJson(const Entry& entry, const void* root_object);

// Converts JSON to the field's value and checks it. Returns false and sets `error` if the value doesn't fit.
bool ToScalar(const FieldInfo& field, const Json::Value& value, Scalar* scalar, std::string* error);

// The name of a field's type, as the schema and the help show it.
std::string_view TypeName(const FieldInfo& field);

// When values are set.
enum class Stage {
  kCreate,   // while the object is created: every parameter of the object can be set
  kRunning,  // while it runs: only dynamic parameters
};

struct SetResult {
  std::string error;                 // empty on success
  std::vector<std::string> applied;  // keys stored, in order
  std::vector<std::string> skipped;  // keys of other components, skipped while the object is created
};

// Every parameter of a catalog, indexed by key. Build it once per process: it depends only on the tables.
class Index {
public:
  explicit Index(Catalog catalog);  // throws std::logic_error if two parameters share a key

  const Catalog& GetCatalog() const { return catalog_; }
  const std::vector<Entry>& Entries() const { return entries_; }

  // The catalog root whose table is `fields`. Throws std::logic_error if there is none.
  size_t RootOf(const FieldInfo* fields) const;

private:
  Catalog catalog_;
  std::vector<Entry> entries_;
};

// Stores `values` into `object`, the settings struct of the root whose table is `fields`: its single storage place.
// Applies key by key and stops at the first key that fails; the keys before it stay stored. Every key is checked
// against the whole catalog. A key of another root is skipped while the object is created, and is an error while it
// runs. Writers are serialized; readers read `object` directly and never wait.
SetResult Set(const Index& index, const FieldInfo* fields, void* object, const ValueSet& values, Stage stage);

// The values of the root whose table is `fields`, read from `object`, optionally only those that differ from the
// defaults. Sorted by key.
ValueSet Get(const Index& index, const FieldInfo* fields, const void* object, bool non_default_only);

// "<key>: <reason>", followed by the keys applied before it, for exceptions and error messages.
std::string Describe(const SetResult& result);

}  // namespace cuvslam::params
