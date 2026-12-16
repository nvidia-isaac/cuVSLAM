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

// Declaring parameters: a constexpr table under each struct describes its members.
//
//   struct Params {
//     params::Param<int32_t> num_desired_tracks = 450;  // dynamic
//     bool ransac_filter = false;                       // set at start
//   };
//   inline constexpr params::FieldInfo kParamsFields[] = {
//       params::Field<&Params::num_desired_tracks>("num_desired_tracks")
//           .Range(50, 2000)
//           .Tier(params::Tier::kPublic)
//           .Doc("Feature tracks kept alive in each primary camera."),
//       params::Field<&Params::ransac_filter>("ransac_filter")
//           .Tier(params::Tier::kFineTunable)
//           .Doc("Rejects tracks that disagree with a RANSAC motion estimate."),
//   };
//   static_assert(params::FieldCount<Params>() == std::size(kParamsFields));
//
// The calls after Field() can come in any order. Whether a field is dynamic comes from its type: a Param<T> member is
// dynamic, a plain member is set at start. The default is the member initializer.
//
// Every value has one key and one storage place: the key is the path of groups to the struct the value lives in,
// then the member's name, such as odometry.sof.box3_prefilter.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "params/param.h"

namespace cuvslam::params {

enum class Tier : uint8_t {
  kPublic,       // the stable user API
  kFineTunable,  // exposed to users and agents for tuning
  kDeveloper,    // for debugging only
};

enum class Type : uint8_t { kBool, kInt, kUInt, kFloat, kEnum, kString, kIntList, kGroup, kDerived };

// One named value of an enum field.
struct EnumName {
  std::string_view name;
  int64_t value;
};

// A value on its way into or out of a field. Only the member that matches the field's type is used.
struct Scalar {
  bool b = false;
  int64_t i = 0;
  uint64_t u = 0;
  double f = 0;
  std::string s;
  std::vector<int64_t> list;
};

using StoreFn = void (*)(void* object, const Scalar& value);
using LoadFn = Scalar (*)(const void* object);
using MemberFn = void* (*)(void* object);

// The type-erased description of one member. Tables of FieldInfo are constexpr and have static storage.
struct FieldInfo {
  std::string_view key;  // relative to the group; empty for a derived field
  Type type = Type::kDerived;
  Tier tier = Tier::kDeveloper;
  bool dynamic = false;
  bool output_path = false;  // names where cuVSLAM writes; a dataset file cannot set it
  double type_min = 0;       // the limits of the C++ type, for numbers
  double type_max = 0;
  bool has_range = false;
  double min = 0;
  double max = 0;
  bool has_recommended = false;
  double recommended_min = 0;
  double recommended_max = 0;
  std::string_view unit;
  std::string_view effect;
  std::string_view doc;
  const EnumName* names = nullptr;
  size_t names_count = 0;
  const FieldInfo* group = nullptr;  // the fields of a group
  size_t group_count = 0;
  MemberFn member = nullptr;  // a group's subobject inside its parent
  StoreFn store = nullptr;    // a leaf's value
  LoadFn load = nullptr;
};

namespace detail {

template <class T>
struct MemberPointer;

template <class C, class M>
struct MemberPointer<M C::*> {
  using Class = C;
  using Member = M;
};

template <class M>
struct ValueOf {
  using type = M;
};

template <class T>
struct ValueOf<Param<T>> {
  using type = T;
};

template <class T>
struct IsIntVector : std::false_type {};

template <class T, class A>
struct IsIntVector<std::vector<T, A>> : std::bool_constant<std::is_integral_v<T> && !std::is_same_v<T, bool>> {};

template <class V>
constexpr Type TypeOf() {
  if constexpr (std::is_same_v<V, bool>) {
    return Type::kBool;
  } else if constexpr (std::is_enum_v<V>) {
    return Type::kEnum;
  } else if constexpr (std::is_integral_v<V> && std::is_signed_v<V>) {
    return Type::kInt;
  } else if constexpr (std::is_integral_v<V>) {
    return Type::kUInt;
  } else if constexpr (std::is_floating_point_v<V>) {
    return Type::kFloat;
  } else if constexpr (std::is_same_v<V, std::string>) {
    return Type::kString;
  } else if constexpr (IsIntVector<V>::value) {
    return Type::kIntList;
  } else {
    static_assert(sizeof(V) == 0, "unsupported parameter type: use params::Group or params::Derived");
    return Type::kDerived;
  }
}

template <class V>
V FromScalar(const Scalar& value) {
  if constexpr (std::is_same_v<V, bool>) {
    return value.b;
  } else if constexpr (std::is_enum_v<V>) {
    return static_cast<V>(value.i);
  } else if constexpr (std::is_integral_v<V> && std::is_signed_v<V>) {
    return static_cast<V>(value.i);
  } else if constexpr (std::is_integral_v<V>) {
    return static_cast<V>(value.u);
  } else if constexpr (std::is_floating_point_v<V>) {
    return static_cast<V>(value.f);
  } else if constexpr (std::is_same_v<V, std::string>) {
    return value.s;
  } else {
    V list;
    for (int64_t item : value.list) {
      list.push_back(static_cast<typename V::value_type>(item));
    }
    return list;
  }
}

template <class V>
Scalar ToScalar(const V& value) {
  Scalar scalar;
  if constexpr (std::is_same_v<V, bool>) {
    scalar.b = value;
  } else if constexpr (std::is_enum_v<V>) {
    scalar.i = static_cast<int64_t>(value);
  } else if constexpr (std::is_integral_v<V> && std::is_signed_v<V>) {
    scalar.i = value;
  } else if constexpr (std::is_integral_v<V>) {
    scalar.u = value;
  } else if constexpr (std::is_floating_point_v<V>) {
    scalar.f = value;
  } else if constexpr (std::is_same_v<V, std::string>) {
    scalar.s = value;
  } else {
    for (const auto& item : value) {
      scalar.list.push_back(static_cast<int64_t>(item));
    }
  }
  return scalar;
}

template <auto Member>
void Store(void* object, const Scalar& value) {
  using MP = MemberPointer<decltype(Member)>;
  using M = typename MP::Member;
  using V = typename ValueOf<M>::type;
  auto& field = static_cast<typename MP::Class*>(object)->*Member;
  if constexpr (kIsParam<M>) {
    field.Set(FromScalar<V>(value));
  } else {
    field = FromScalar<V>(value);
  }
}

template <auto Member>
Scalar Load(const void* object) {
  using MP = MemberPointer<decltype(Member)>;
  using M = typename MP::Member;
  const auto& field = static_cast<const typename MP::Class*>(object)->*Member;
  if constexpr (kIsParam<M>) {
    return ToScalar(field.Get());
  } else {
    return ToScalar(field);
  }
}

template <auto Member>
void* SubObject(void* object) {
  using MP = MemberPointer<decltype(Member)>;
  return &(static_cast<typename MP::Class*>(object)->*Member);
}

// Converts to any type, for counting the members of an aggregate.
struct AnyMember {
  template <class T>
  constexpr operator T() const;  // NOLINT: declared only; used in unevaluated contexts
};

template <class T, class Indices, class = void>
struct IsBraceConstructible : std::false_type {};

template <class T, size_t... I>
struct IsBraceConstructible<T, std::index_sequence<I...>, std::void_t<decltype(T{(void(I), AnyMember{})...})>>
    : std::true_type {};

template <class T, size_t N>
constexpr size_t CountMembers() {
  if constexpr (IsBraceConstructible<T, std::make_index_sequence<N + 1>>::value) {
    return CountMembers<T, N + 1>();
  } else {
    return N;
  }
}

}  // namespace detail

// A parameter on its way into a table: Field() makes it, and each call adds to its description and returns it. V is
// the member's value type, so a call that does not fit the member does not compile.
template <class V>
class FieldBuilder {
public:
  constexpr explicit FieldBuilder(const FieldInfo& info) : info_(info) {}

  // The valid values; a value outside them is rejected.
  constexpr FieldBuilder Range(double min, double max) const {
    static_assert(kIsNumber, "Range needs a number field");
    FieldBuilder next = *this;
    next.info_.has_range = true;
    next.info_.min = min;
    next.info_.max = max;
    return next;
  }
  // The values that work well, for help and the schema.
  constexpr FieldBuilder Recommended(double min, double max) const {
    static_assert(kIsNumber, "Recommended needs a number field");
    FieldBuilder next = *this;
    next.info_.has_recommended = true;
    next.info_.recommended_min = min;
    next.info_.recommended_max = max;
    return next;
  }
  // Who the parameter is for; kDeveloper when not called.
  constexpr FieldBuilder Tier(params::Tier tier) const {
    FieldBuilder next = *this;
    next.info_.tier = tier;
    return next;
  }
  constexpr FieldBuilder Unit(std::string_view unit) const {
    FieldBuilder next = *this;
    next.info_.unit = unit;
    return next;
  }
  // What changing the value does, such as "More tracks: more robust, slower."
  constexpr FieldBuilder Effect(std::string_view effect) const {
    FieldBuilder next = *this;
    next.info_.effect = effect;
    return next;
  }
  constexpr FieldBuilder Doc(std::string_view doc) const {
    FieldBuilder next = *this;
    next.info_.doc = doc;
    return next;
  }
  // The value names where cuVSLAM writes, such as a directory it replaces. Only the caller sets it, never the "params"
  // of a dataset file, and a debug dump does not record it.
  constexpr FieldBuilder OutputPath() const {
    static_assert(std::is_same_v<V, std::string>, "OutputPath needs a string field");
    FieldBuilder next = *this;
    next.info_.output_path = true;
    return next;
  }
  // The names of an enum's values; an enum field needs them.
  template <size_t N>
  constexpr FieldBuilder Names(const EnumName (&names)[N]) const {
    static_assert(std::is_enum_v<V>, "Names needs an enum field");
    FieldBuilder next = *this;
    next.info_.names = names;
    next.info_.names_count = N;
    return next;
  }

  constexpr operator FieldInfo() const {  // NOLINT: a table entry converts implicitly
    if (info_.type == Type::kEnum && info_.names == nullptr) {
      throw "an enum field needs Names()";  // a compile error when the table is constant-evaluated
    }
    return info_;
  }

private:
  static constexpr bool kIsNumber = std::is_arithmetic_v<V> && !std::is_same_v<V, bool>;

  FieldInfo info_;
};

// A parameter: a member with a key, the member's name. The calls after it can come in any order.
template <auto Member>
constexpr FieldBuilder<typename detail::ValueOf<typename detail::MemberPointer<decltype(Member)>::Member>::type> Field(
    std::string_view key) {
  using M = typename detail::MemberPointer<decltype(Member)>::Member;
  using V = typename detail::ValueOf<M>::type;
  FieldInfo info;
  info.key = key;
  info.type = detail::TypeOf<V>();
  info.dynamic = kIsParam<M>;
  if constexpr (std::is_arithmetic_v<V> && !std::is_same_v<V, bool>) {
    info.type_min = static_cast<double>(std::numeric_limits<V>::lowest());
    info.type_max = static_cast<double>(std::numeric_limits<V>::max());
  }
  info.store = &detail::Store<Member>;
  info.load = &detail::Load<Member>;
  return FieldBuilder<V>(info);
}

// A struct member whose fields are described by their own table. Its fields' keys are prefixed with `key`; with an
// empty `key` they are keys of the enclosing struct.
template <auto Member, size_t N>
constexpr FieldInfo Group(std::string_view key, const FieldInfo (&fields)[N]) {
  FieldInfo info;
  info.key = key;
  info.type = Type::kGroup;
  info.group = fields;
  info.group_count = N;
  info.member = &detail::SubObject<Member>;
  return info;
}

// A member that is not a parameter of its own, for example one derived from the rig. It is listed
// so the table stays complete, and `note` says where its value comes from.
template <auto Member>
constexpr FieldInfo Derived(std::string_view note) {
  FieldInfo info;
  info.type = Type::kDerived;
  info.doc = note;
  return info;
}

// The number of members of an aggregate, for checking that a table lists every member.
template <class T>
constexpr size_t FieldCount() {
  static_assert(std::is_aggregate_v<T>, "a parameter struct must be an aggregate");
  return detail::CountMembers<T, 0>();
}

}  // namespace cuvslam::params
