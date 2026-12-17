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

Odometry modes
--------------

Odometry supports several modes — see `cuvslam::Odometry::OdometryMode` for the enum
and per-mode requirements. `Multisensor` accepts at least one RGB-D camera or one overlapping camera
pair, with an optional IMU, and requires a cuNLS-enabled build. It is configured through
`cuvslam::Odometry::MultisensorSettings`. A high-level mode chooser table lives in the top-level
README's "Odometry modes" section.

For saving maps and relocalizing with `LocalizeInMap`, see [load_map.md](load_map.md). For global localization
(`LocalizeInMap` without a guess pose), recognizing a place from a single frame, and closing loops from it, see
[place_recognition.md](place_recognition.md). For mapping into a map file on disk with
`cuvslam::Slam::Config::map_path` and extending it across sessions, see [large_scale_map.md](large_scale_map.md).

---

Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
