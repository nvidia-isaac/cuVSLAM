# Changelog

## Unreleased

Parameters replace the configuration structs: every tunable value has one key, one default and one storage place,
and `Odometry`, `Slam` and `Tracker` take a list of keys and values instead of `Config`. The C++ tools no longer use
gflags.

### Added

- A parameter registry. Every tunable value has a key whose first segment names its component, such as
  `odometry.odometry_mode`, `odometry.sof.num_desired_tracks` or `slam.max_pose_graph_nodes`. After the component come
  its groups, such as `sof` for the feature tracker, then the member's C++ name, with no aliases. `SetParams()` and
  `GetParams()` change and read them; `SetParams()` changes only dynamic parameters:
  `odometry.sof.num_desired_tracks`, `odometry.kf.survivor_from_last`, `odometry.kf.max_timedelta_between_kfs_s`,
  `odometry.sba.*` except `async` and `num_inertial_fixed_sba_frames`, and `odometry.sm.*`. `ResolveParams()` merges
  the `"params"` object of an EDEX header or a dataset .cfg file, JSON profiles and `key=value` strings, and rejects a
  dataset file that sets an output location, `odometry.debug_dump_directory` or `slam.map_path`; `GetParamSchema()`
  describes every key. Python has the same calls: `params`, `set_params`, `get_params`, `cuvslam.resolve_params()`,
  `cuvslam.param_schema()`, and `cuvslam.utils.add_param_arguments()` for the tools' `--profile`, `--set` and
  `--help-params` options
- A debug dump writes the odometry parameters into its EDEX header, except its own directory, so `ResolveParams()`
  with the dump restores the odometry settings of the run. The SLAM parameters are not written

### Changed

- `Odometry(rig, params)`, `Slam(rig, primary_cameras, params)`, `Tracker(rig, mode, params)` and
  `VprVocabularyBuilder(params)` replace the constructors that took `Odometry::Config`, `Slam::Config` and
  `Slam::VprSettings`; Python takes a dict, such as `{"odometry.odometry_mode": "inertial"}`
- `Tracker`'s mode now sets `odometry.sba.async` and `slam.reproduce_mode` instead of checking configs against it; params
  that contradict the mode are rejected, and `slam.*` keys are ignored in the odometry-only modes
- The C++ tools take `--key=value` or `--key value` and `--set KEY=VALUE` for library parameters; `--help` lists a
  tool's options and `--help-params` the parameters. `cuvslam_api_launcher` drops its `-cfg_*` and `-debug_dump` flags,
  for example `-cfg_odom_mode 3` is now `--set odometry.odometry_mode=mono` and `-cfg_enable_slam` is `--enable_slam`.
  `cuvslam_api_test` reads its dataset folder from `CUVSLAM_API_TEST_DATA_FOLDER`
- The C++ archives and the Python wheels no longer ship the AnyLoc ONNX model and its reference arrays, which made up
  59 MB of each package. `cuvslam.build_anyloc_engine()` and the archives' `share/cuvslam/anyloc/build_anyloc_engine.sh`
  download the pinned DINOv2 source and checkpoint and export the model on the host before they build the engine,
  which takes network access, curl and [uv](https://docs.astral.sh/uv/). The Python wheels now depend on uv, and
  `build_anyloc_engine()` takes a `work_dir` that keeps the downloads for the next call
- Building the AnyLoc engine from source runs the same script and needs uv instead of a Python 3.10 to 3.12 with the
  venv module. `CUVSLAM_ANYLOC_PYTHON` and `CUVSLAM_DINOV2_CHECKPOINT` are gone: without network access, put the
  downloads into the build tree's `anyloc/`

### Removed

- `Odometry::Config`, `Odometry::OdometryMode`, `Odometry::MulticameraMode`, `Odometry::RGBDSettings`,
  `Odometry::MultisensorSettings`, `Slam::Config`, `Slam::VprSettings`, `Slam::LoopClosureMode` and their Python
  classes. Most fields became the keys of the same names, such as `odometry.use_gpu` or `slam.map_path`; these
  have new names:
  - `async_sba` is `odometry.sba.async`, `use_motion_model` is `odometry.use_prediction`
  - `use_denoising` is `odometry.sof.box3_prefilter`; `rectified_stereo_camera`, `multicam_mode`, `min_depth` and
    `max_depth` are under `odometry.sof.`
  - `sync_mode` is `slam.reproduce_mode`, `max_map_size` is `slam.max_pose_graph_nodes`
  - `map_cell_size` and `max_landmarks_in_cell` are `slam.spatial_index_options.cell_size` and
    `slam.spatial_index_options.max_landmarks_in_cell`; `pose_graph_optimizer` is `slam.pgo_options.type`
  - `use_vpr` is `slam.vpr_options.enabled`; the `vpr_settings` fields are under `slam.vpr_options.`, with
    `vocabulary_min_keyframes` and `vocabulary_max_keyframes` as `min_training_keyframes` and `max_training_keyframes`
  - `loop_closure_mode` is `slam.loop_closure_solver_type`, and its `lsi` value is `two_steps_easy`
- `cuvslam::internal::Internals`, the `internals` argument of `Odometry::Track()`, `cuvslam2_internal.h`,
  `Odometry::ApplyPersistentInternalParameters()` and Python `Odometry.Internals`, `Odometry.apply_expert_parameters`
  and `cuvslam.utils.load_internals_from_file`. Use `params` and `SetParams()`. The per-frame keyframe override
  `kf_override_frame_selection` is gone without a replacement
- The Python YAML loaders in `cuvslam.utils` and the package's pyyaml dependency; use JSON profiles with
  `cuvslam.resolve_params()`
- The gflags dependency, and the flags of the C++ tools that duplicated library parameters, such as
  `--num_desired_tracks` or `--expert_sba_*`; use `--set`

### Fixed

- `Odometry::Track()` replaced the rig's image borders and the denoising setting with defaults on every frame, so
  features were selected inside the borders
- Lowering `odometry.sof.num_desired_tracks` below the number of live tracks no longer underflows the number of
  tracks to select

## [18.0.0] - 2026-11-13

Adds visual global localization: SLAM finds the rig in a saved map without a guess pose, using AnyLoc visual place
recognition on TensorRT. `Tracker` now takes an explicit mode, and the Python wheels are renamed `cuvslam-cu12` and
`cuvslam-cu13`.

### Changed

- `Tracker` now takes a required `Tracker::Mode` (`cuvslam.Tracker.Mode` in Python) as its second
  constructor argument, choosing between odometry alone or odometry with SLAM, and between running
  the bundle adjuster and SLAM on background threads (realtime) or in the calling thread (offline).
  The mode has to agree with `Odometry::Config::async_sba` and `Slam::Config::sync_mode`: `Tracker`
  checks them and throws `std::invalid_argument` on a mismatch rather than overwriting them. A
  `slam_config` is now rejected in the odometry-only modes
- Python wheels are now named `cuvslam-cu12` and `cuvslam-cu13` instead of `cuvslam` with a `+cu12`/`+cu13` local
  version. Uninstall an existing `cuvslam` before installing them; `import cuvslam` warns when several cuVSLAM
  distributions are installed
- The compiled Python module is now the private `cuvslam._cuvslam` (was `cuvslam.pycuvslam`); import from `cuvslam`
- The Python package requires Python 3.10 or newer, and its wheels include the license (NVIDIA Community License,
  previously described as "Other/Proprietary") and a project description
- A `Slam` destroyed on its own SLAM thread, because a callback held the last reference to it or to the `Tracker`
  that holds it, now calls `std::terminate`. Its teardown used to run on a detached thread, which could crash the
  process at exit
- Python `Slam.save_map`, `flush_map`, `localize_in_map` and `recognize_place_by_frame` take no callbacks and return
  a request instead (`Slam.MapWriteRequest`, `Slam.LocalizationRequest`, `Slam.PlaceRecognitionRequest`), with
  `done()`, `wait(timeout)` and `result(timeout)`; the latter two wait without holding the GIL. `localize_in_map`
  loses its `start_cb` and `finish_cb` arguments, and its request has `started()`. No Python code runs on the SLAM
  thread anymore, and a request does not keep its `Slam` alive
- `Slam::LocalizeInMap` takes `const Pose* guess_pose` (nullptr: place recognition) instead of `const Pose&`, and an
  optional `attach` that makes the session write its map into the loaded folder
- `Slam::Config::map_cache_path` is now `map_path`, a `std::string` (`map_path` in Python). With it set, the new
  `FlushMap` (`flush_map`) saves the map there and `SaveMap` fails
- CUDA builds need TensorRT 8.6+ and build the AnyLoc engine, which needs a GPU and network access.
  `-DUSE_TENSORRT=OFF` skips both; `-DCUVSLAM_BUILD_ANYLOC_ENGINE=OFF` skips only the engine

### Added

- Visual global localization: with `Slam::Config::use_vpr` and an AnyLoc engine (`VprSettings::model_path`),
  `LocalizeInMap` finds the rig in a saved map without a guess pose, verifying up to
  `LocalizationSettings::vpr_candidates` places that visual place recognition (DINOv2 and VLAD on TensorRT) proposes
- `Slam::RecognizePlaceByFrame` (`recognize_place_by_frame`), and `LoopClosureMode::VPR`, which looks for loop
  closures at recognized places
- `VprVocabularyBuilder` and `VprSettings::vocabulary_path`: one place recognition vocabulary for all sessions of an
  operating domain
- AnyLoc engine builder: `anyloc_engine_builder` with its model in the C++ archives, `cuvslam.build_anyloc_engine` in
  the wheels
- `cuvslam_vpr_reporter` and `cuvslam_vpr_vocabulary` tools, and `--use_vpr` and `--loop_closure_mode` in
  `cuvslam_tracker` and `cuvslam_reporter`
- `IsCudaBuild()` (`cuvslam.is_cuda_build()` in Python): whether the library is built with CUDA support
- `cuda` extra for the Python wheels (x86_64 and Jetson Thor): `pip install "<wheel>[cuda]"` installs the cuBLAS,
  cuSOLVER and cuSPARSE wheels from PyPI, so no system CUDA Toolkit is needed
- `tensorrt` extra for the Python wheels (x86_64 and Jetson Thor): installs NVIDIA's TensorRT wheel of the version the
  cuVSLAM wheels are built against, for visual place recognition (`use_vpr`)
- Python wheels for Python 3.10, 3.11 and 3.12+ (`cp312-abi3`) on every target. x86_64 wheels are built on
  Ubuntu 22.04 and also install on newer releases, replacing the separate Ubuntu 24.04 wheels
- `Slam::Config::delay_warning_queue_size`: warns in verbose mode when more than the configured number of commands
  are queued to the SLAM thread, meaning SLAM falls behind odometry

### Fixed

- Python `cp312-abi3` wheels now use the stable ABI. They were plain CPython 3.12 builds, which installed on
  Python 3.13 and newer but could not be imported there
- Unsynchronized reads of the SLAM engine during map localization (`LocalizeInMapCmd::Execute`)
- Unnecessary mutex contention in `AsyncSlam::GetSlamPose()`
- CPU Mono odometry could throw `std::length_error` after forced keyframes (`Internals::kf_override_frame_selection`)
- In builds without CUDA, `use_gpu` defaults to false and `true` throws `std::invalid_argument`. Map localization
  never succeeded there with the old default of `true`

### Security

- Updated auxiliary Python dependencies to Pillow 12.3.0 (CVE-2026-25990, CVE-2026-42311,
  CVE-2026-54058, CVE-2026-59197), NumPy 2.2.6 (CVE-2021-34141, CVE-2021-41495,
  CVE-2021-41496), SciPy 1.15.3 (CVE-2023-25399, CVE-2023-29824), fonttools 4.60.2
  (CVE-2025-66034), and optional WeasyPrint 70.0 (CVE-2025-68616, CVE-2026-49452,
  CVE-2026-55073)
- Updated auxiliary Python dependencies on Python 3.11 and newer to Pillow 13.0.0 (38 Black Duck
  advisories, BDSA-2026-37840 to BDSA-2026-38134) and, in the AnyLoc export venv, filelock 4.2.7
  (11 advisories, BDSA-2026-38098 to BDSA-2026-38635). Neither has a fixed release for Python 3.10,
  which stays on Pillow 12.3.0 and filelock 4.0.12

## [17.0.1] - 2026-10-08

### Fixed

- Process abort (`std::out_of_range` on the bundle adjustment thread) in Multisensor and Inertial odometry with an IMU and asynchronous SBA
- Untriangulated landmarks receiving invalid positions from bundle adjustment before gravity is initialized
- Track masks: invalid masks are rejected, an all-excluding mask no longer throws `cudaErrorInvalidValue` in
  Multisensor mode, GPU masks apply to the current frame, and masks of another resolution are resized before masking
  depth

## [17.0.0] - 2026-07-21

Adds cuNLS-based multisensor fusion, improves tracking and SLAM robustness, and expands evaluation tooling.

### Added

- Multisensor odometry mode for mixed RGB/RGB-D camera rigs with optional IMU fusion
- C++ and Python multisensor settings and TartanGround and RealSense examples

### Changed

- Enabled cuNLS by default
- Improved cross-camera feature tracking with rig-aware reprojection and reduced per-frame odometry allocations
- Split `Slam::Track()` into a void tracking call and `Slam::GetPose()`
- Updated Rerun SDK integration and example visualizations

### Fixed

- Inertial tracking during image blackouts
- Races in map save/load and asynchronous SLAM localization updates, other SLAM fixes

### Security

- Added overflow checks to CUDA allocation-size calculations

## [16.0.0] - 2026-06-02

Bugfixes in IMU integration, SLAM map loading, etc.

### Added

- Load-map documentation
- Missing tests for Python bindings

### Changed

- Refactored string-based settings to use enums
- Posegraph code cleanup
- Improved build support for native ARM targets

### Fixed

- Two IMU integration bugs causing stereo+IMU to underperform stereo-only
- SLAM jump after map load
- Cross-stream memory visibility race on Blackwell (sm_121)
- CUDA architecture selection logic

## [15.0.0] - 2026-03-02

Initial open-source release.

### Added

- Cached map-to-disk SLAM mode
- RGBD pipeline optimization
- Rerun visualization of internal cuVSLAM data
- Examples moved into the repository (from a previously separate pycuvslam repo)
- Troubleshooting guide (`TROUBLESHOOTING.md`)

### Changed

- New NVIDIA Community License
- Switched to semantic versioning (from this release onward)
- SLAM internal refactoring is in progress
- Removed JPEG/PNG dependencies from libcuvslam
- Opened cuVSLAM API to accept user-provided `cudaStream_t`
- CMake 4+ build compatibility

### Removed

- C API (superseded by C++ API)
- Several internal methods and unused parameters from public SLAM API

### Fixed

- Memory leaks
- RGBD depth mask bug
- Multiple other bugfixes

### Security

- Updated libpng version
