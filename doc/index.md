cuVSLAM: CUDA-Accelerated Visual Odometry and Mapping
=====================================================

This page provides documentation for cuVSLAM C++ API.

The API has three classes. `cuvslam::Odometry` tracks the rig pose from camera and IMU data, and
`cuvslam::Slam` builds a map from odometry results, closes loops, and saves and reloads maps.
`cuvslam::Tracker` combines the two behind one interface and is the recommended entry point: it runs
the per-frame sequence both classes require and returns the odometry pose together with an optional
SLAM pose, available only when SLAM is enabled and odometry produces a pose. Module-specific queries
and operations go through `cuvslam::Tracker::GetOdometry` and `cuvslam::Tracker::GetSlam`; use
standalone `cuvslam::Odometry` and `cuvslam::Slam` instances when you need to drive their `Track()`
methods directly.

Which one you need, odometry, SLAM, or both, is explained in the top-level README's "Odometry,
SLAM, and Tracker" section.

All three take their settings as parameters: a list of `cuvslam::ParamValue`, each a key and a
JSON-text value, such as `{"odometry.odometry_mode", "\"inertial\""}`. `cuvslam::GetParamSchema()`
lists every key with its type, default and range, and `cuvslam::ResolveParams()` reads them from
files and `key=value` strings.

Odometry modes
--------------

Odometry supports several modes, selected with the `odometry.odometry_mode` parameter — see the
`cuvslam::Odometry` constructor for per-mode requirements. `multisensor` accepts at least one RGB-D
camera or one overlapping camera pair, with an optional IMU, and requires a cuNLS-enabled build. It
is configured through the `odometry.multisensor_settings.*` parameters. A high-level mode chooser
table lives in the top-level README's "Odometry modes" section.

For saving maps and relocalizing with `LocalizeInMap`, see [load_map.md](load_map.md). For global localization
(`LocalizeInMap` without a guess pose), recognizing a place from a single frame, and closing loops from it, see
[place_recognition.md](place_recognition.md). For mapping into a map file on disk with the
`slam.map_path` parameter and extending it across sessions, see [large_scale_map.md](large_scale_map.md).

---

Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
