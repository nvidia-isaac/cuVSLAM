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

#include <atomic>
#include <type_traits>

namespace cuvslam::params {

// A dynamic parameter: its value can change while odometry or SLAM runs.
//
// Readers call Get() once per unit of work (one Track() call, one SBA run, one SLAM step) and keep the
// value in a local. Get() is a relaxed atomic load, which compiles to a plain load: no lock, no allocation,
// no string lookup. Values that must change together belong in one Param of a small struct.
//
// A struct with a Param member cannot be copied, so readers keep a reference to the live value instead of
// a snapshot that would miss updates.
template <class T>
class Param {
  static_assert(std::is_trivially_copyable_v<T>, "a dynamic parameter is read by value");
  static_assert(sizeof(T) <= 8, "a dynamic parameter is one atomic word");
  static_assert(std::atomic<T>::is_always_lock_free, "a dynamic parameter never locks");

public:
  using ValueType = T;

  constexpr Param(T value) noexcept : value_(value) {}  // NOLINT: implicit, so a member reads `Param<int> x = 3;`
  Param(const Param&) = delete;
  Param& operator=(const Param&) = delete;

  T Get() const noexcept { return value_.load(std::memory_order_relaxed); }

  // Stores a new value. The registry calls it for SetParams. An owner may also call it before any reader starts.
  void Set(T value) noexcept { value_.store(value, std::memory_order_relaxed); }

private:
  std::atomic<T> value_;
};

template <class T>
struct IsParam : std::false_type {};

template <class T>
struct IsParam<Param<T>> : std::true_type {};

template <class T>
inline constexpr bool kIsParam = IsParam<T>::value;

}  // namespace cuvslam::params
