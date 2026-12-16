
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

#include <functional>
#include <list>

#include "common/types.h"
#include "params/field.h"
#include "params/param.h"

namespace cuvslam::pipelines {

// Every field is dynamic and read on each state-machine step.
struct StateMachineSettings {
  // Hard cap on inter-frame gap. Anything larger triggers a full reset (the IMU preintegration is
  // no longer trustworthy across that gap).
  params::Param<int64_t> max_integration_time_ns = 1'000'000'000;

  // Minimum number of keyframes that must accumulate before gravity init is attempted.
  params::Param<size_t> min_num_kf_for_gravity = 20;

  // Minimum time span covered by the keyframe history before gravity init is attempted.
  params::Param<int64_t> min_time_period_ns = 2'000'000'000;  // 2s

  // Sliding-window size for the keyframe history. Older keyframes are dropped.
  params::Param<int64_t> max_time_period_ns = 25'000'000'000;  // 25s

  // Period at which gravity is re-estimated once the SM is in the Ok state. Set to a very large
  // value (e.g. the default 5e12 = ~83 min) to effectively disable periodic re-estimation; gravity
  // is then estimated once at boot only.
  params::Param<int64_t> gravity_update_period_ns = 5'000'000'000'000;
};

inline constexpr params::FieldInfo kStateMachineSettingsFields[] = {
    params::Field<&StateMachineSettings::max_integration_time_ns>("max_integration_time_ns")
        .Range(0, 1e18)
        .Unit("ns")
        .Tier(params::Tier::kFineTunable)
        .Doc("Longest gap between frames that IMU integration bridges; a longer gap resets the state."),
    params::Field<&StateMachineSettings::min_num_kf_for_gravity>("min_num_kf_for_gravity")
        .Range(0, 100000)
        .Tier(params::Tier::kFineTunable)
        .Doc("Keyframes collected before gravity initialization is attempted."),
    params::Field<&StateMachineSettings::min_time_period_ns>("min_time_period_ns")
        .Range(0, 1e18)
        .Unit("ns")
        .Tier(params::Tier::kFineTunable)
        .Doc("Time the keyframe history must cover before gravity initialization is attempted."),
    params::Field<&StateMachineSettings::max_time_period_ns>("max_time_period_ns")
        .Range(0, 1e18)
        .Unit("ns")
        .Tier(params::Tier::kFineTunable)
        .Doc("Time window of the keyframe history; older keyframes are dropped."),
    params::Field<&StateMachineSettings::gravity_update_period_ns>("gravity_update_period_ns")
        .Range(0, 1e18)
        .Unit("ns")
        .Tier(params::Tier::kFineTunable)
        .Doc("How often gravity is estimated again once the state is Ok."),
};
static_assert(params::FieldCount<StateMachineSettings>() == std::size(kStateMachineSettingsFields));

// Three-state machine driving IMU initialization (gravity / bias / velocity estimation).
//
// Lifecycle:
//   Uninitialized -> Initializing : enough keyframes accumulated to attempt gravity init.
//   Initializing  -> Ok           : the gravity-init callback succeeded.
//   Initializing  -> Initializing : the callback failed; retry on the next keyframe (timeline
//                                   is preserved instead of being wiped).
//   Ok            -> Ok           : after `gravity_update_period_ns` elapsed since last successful
//                                   estimation, the callback fires again to refine gravity. On
//                                   failure, the timeline is preserved and we retry next keyframe.
//   any           -> Uninitialized: explicit Reset, or FrameDropped (gap > max_integration_time_ns).
//
// Per-frame visual-tracking failures (Event::FrameFailed) do NOT clear progress — the keyframe
// timeline only resets on dropped frames or explicit reset.
//
// The live settings are passed to each call, which reads them once, so a SetParams call applies from the next event.
class StateMachine {
public:
  enum class State { Uninitialized, Initializing, Ok };

  enum class Event {
    FrameOk,       // visual tracking succeeded and IMU samples covered the gap
    FrameFailed,   // visual tracking failed but IMU samples were intact (no reset)
    FrameDropped,  // IMU drop or large gap; trigger full reset
    Reset,         // explicit reset (e.g. odometry::reset())
  };

  // Returns true on success. A false return keeps the SM in Initializing so the caller retries on
  // the next keyframe rather than wiping progress.
  using GravityInitFn = std::function<bool(size_t num_kfs)>;

  StateMachine() = default;

  void set_gravity_init_fn(GravityInitFn fn);

  // Single dispatcher. Returns the post-event state.
  State on_event(Event e, int64_t ts_ns, bool is_keyframe, const StateMachineSettings& s);

  State state() const { return state_; }

  void reset();

private:
  bool ready_to_init(int64_t ts_ns, size_t min_num_kf_for_gravity, int64_t min_time_period_ns) const;

  std::list<int64_t> keyframe_timeline_;
  int64_t last_successful_frame_time_ns_ = -1;
  int64_t last_gravity_estimation_time_ns_ = -1;

  GravityInitFn gravity_init_fn_ = nullptr;

  State state_ = State::Uninitialized;
};

}  // namespace cuvslam::pipelines
