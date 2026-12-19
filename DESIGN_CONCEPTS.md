# cuVSLAM Design Concepts

This document captures architectural decisions and design principles for cuVSLAM.
Follow these when making code changes or designing new features.

---

## 1. Parameters live in one registry per object; hot code reads them without lookups

**Rule:** A tunable value is a member of a settings struct, and a constexpr table under the
struct gives it a key, range, tier and doc (`libs/params`). Each `Odometry` and `Slam` owns
its live settings and a registry over them. Values come from `params` at construction and,
for dynamic values, from `SetParams()` while the object runs. Do not add setters, per-frame
override structs or string lookups on the hot path.

**Why:** One owner per value means no copy can go stale. The keys, the schema, the
`--help-params` text and the Python API all come from the same table, so they cannot drift.

**How it works in cuVSLAM:**

- Each component has one settings struct that holds every value: `odom::Settings` for
  odometry, `slam::AsyncSlamOptions` for SLAM. There is no separate `Config` struct.
- Keys start with their component, then name the groups the table declares, such as `sof`
  for `sof_settings`, and end with the member's C++ name: `odometry.sof.box3_prefilter` is
  `odom::Settings::sof_settings.box3_prefilter`, `slam.vpr_options.enabled` is
  `slam::AsyncSlamOptions::vpr_options.enabled`. There are no aliases.
- A string member that names where cuVSLAM writes, such as `odometry.debug_dump_directory`,
  is declared with `.OutputPath()`: an EDEX or .cfg file cannot set it, and a debug dump does
  not record it.
- A member of type `params::Param<T>` is **dynamic**: a relaxed atomic that `SetParams()`
  may change at any time. A plain member is **set at start**.
- Components keep a `const` reference to the live settings. A reader reads each dynamic
  value once per unit of work (a frame, an SBA run) into a local.
- A field that the rig or the mode sets, such as `sof.border_left`, is a `params::Derived`
  entry with no key of its own.

```cpp
struct KeyFrameSettings {
  params::Param<float> survivor_from_last = 41.f;  // dynamic
};
inline constexpr params::FieldInfo kKeyFrameSettingsFields[] = {
    params::Field<&KeyFrameSettings::survivor_from_last>("survivor_from_last")
        .Range(0, 100)
        .Tier(params::Tier::kFineTunable)
        .Doc("Percent of the last keyframe's tracks below which a frame becomes a keyframe."),
};
static_assert(params::FieldCount<KeyFrameSettings>() == std::size(kKeyFrameSettingsFields));
```

**Where to add a parameter:**

1. Add the member and its default to the settings struct. Use `params::Param<T>` only if
   every reader accepts any valid value at any time; a value that sizes buffers stays plain.
2. Add its entry to the struct's table; the `static_assert` fails until you do.
3. For a dynamic value, read it once per unit of work with `.Get()`.

---

## 2. Resolve optional inputs at the API boundary

**Rule:** Optional input is appropriate at an API boundary where a caller may genuinely
omit a value. Internal APIs below that boundary should receive concrete settings whenever
possible.

**Why:** Optionals at every layer of the call stack force every internal function to check
`has_value()` before use. This is noise. Once the public API has resolved an optional to a
concrete value (using a default), the rest of the system should not need to know the value
was ever absent.

**How it works in cuVSLAM:**

The constructors resolve `params` and the rig into the concrete live settings; lower layers
receive `const` references and never see an optional.

```text
Odometry(rig, params)
    └─► odom::Settings, owned by Odometry::Impl, filled from params, then the rig
        └─► IVisualOdometry, IMultiSOF, SBA services: const odom::Settings&   // no optional
```

**What to avoid:**

```cpp
// BAD — optional leaks into internal API
void trackNextFrame(..., std::optional<Settings> sof_settings = std::nullopt);

// BAD — internal function must check presence
if (sof_settings.has_value()) { ... }
```

**Corollary — no default arguments on internal functions:**

Internal functions should not have `= {}` default arguments. That is just a hidden optional.
Every call site should pass the struct explicitly, making the data flow visible in the code.

```cpp
// BAD — hides that data is being passed; caller can silently get wrong defaults
void track(const Settings& sof_settings = {});

// GOOD — caller always states what settings it is using
void track(const Settings& sof_settings);
```

---

## 3. Bundle related parameters into a struct rather than growing argument lists

**Rule:** When a group of parameters is always used together or represents a coherent
configuration unit, wrap them in a named struct. Do not add individual parameters to
function signatures.

**Why:** Long argument lists are fragile (easy to reorder), hard to extend, and obscure
what a function actually needs. A named struct documents intent, can be forwarded as a
single argument through multiple layers, and makes adding new fields backwards-compatible
at the struct level.

**How it works in cuVSLAM:**

- `sof::Settings` — all feature tracking parameters.
- `odom::KeyFrameSettings` — keyframe selection thresholds.
- `sba::Settings`, `pnp::PNPSettings`, etc. — each subsystem owns its config struct.
- `odom::Settings` — groups them all; it is the root of the odometry parameters.
- `pipelines::SolverPerFrameSettings` — references to the solver's part of `odom::Settings`.

When a solver needs another settings category, add a reference to
`SolverPerFrameSettings` rather than new function parameters.

---

## 4. Configuration and parameters

| Kind | Example | Where it lives | When it can change |
|---|---|---|---|
| **Configuration** | GPU on/off, odometry mode, data export, such as `odometry.use_gpu` | A plain member of the component's settings struct, tier `public` | At construction, through `params` |
| **Set-at-start parameter** | `odometry.sof.ransac_filter`, `odometry.vo_pnp.max_iteration` | A plain member of a settings struct with a table entry | At construction, through `params` |
| **Dynamic parameter** | `odometry.sof.num_desired_tracks`, `odometry.kf.*`, `odometry.sm.*`, `odometry.sba.*` except the set-at-start `async` and `num_inertial_fixed_sba_frames` | A `params::Param<T>` member | Any time, through `SetParams()` |

`cuvslam::GetParamSchema()` (Python `cuvslam.param_schema()`) lists every key with its type,
default, range, tier (`public`, `fine_tunable` or `developer`) and whether it is dynamic.
A normal user feature is a key with tier `public`, or another public API; a low-level
solver value is `fine_tunable` or `developer`.
