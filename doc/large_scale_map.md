# cuVSLAM: Large-Scale Maps

By default `Slam` keeps its map in memory, and `SaveMap` writes a copy of it to a folder. With
`Slam::Config::map_path` (Python: `Slam.Config.map_path`) the session runs in connected mode: it maps into an LMDB map
file in the folder `map_path` names instead, and `FlushMap` writes the map there. A later session continues the same
map with `LocalizeInMap` and `attach`, and reads its landmarks from disk as it needs them rather than loading them into
memory.
Localizing in a saved map in general is covered in [load_map.md](load_map.md).

## How it works

A map folder holds one memory-mapped LMDB file, `data.mdb`, whether `SaveMap` or a session with `map_path` wrote it,
so either can be loaded with `LocalizeInMap` and attached.

While a session maps into a map file, it writes each landmark's descriptor to the file and frees it from memory once
the landmark leaves the cameras' view, or at the latest 60 s after it was mapped. The rest of the map stays in memory
for the whole session, as without `map_path`, and is written as this table shows, and also before `LocalizeInMap`
switches the session to another map:

| Session | `FlushMap` and destroying `Slam` | `SaveMap(folder)` |
|---------|----------------------------------|-------------------|
| In memory (default) | write nothing (`FlushMap` fails) | writes the map to `folder` |
| With `map_path` | write the map to `map_path` | fails |
| After `LocalizeInMap` with `attach` | write the map to the loaded folder | fails |
| After `LocalizeInMap` without `attach` | write nothing (`FlushMap` fails); the loaded folder does not change | writes the loaded map and the session's changes to another `folder` |

`LocalizeInMap` reads a map folder's pose graph and place recognition map in full, and its landmarks only as the
session needs them; landmarks it reads stay in memory for the rest of the session. Landmark memory therefore grows
with the area the session visits, not with the size of the map.

## Using it

```python
import cuvslam as vslam

# Mapping run: the session maps into the map file at map_path.
slam_cfg = vslam.Slam.Config(sync_mode=True, max_map_size=0, map_path='/path/to/map')
tracker = vslam.Tracker(rig, vslam.Tracker.Mode.OdometryWithSlamOffline, odom_cfg, slam_cfg)
for timestamp, images in sequence:
    tracker.track(timestamp, images)
if not tracker.slam.flush_map().result():
    raise RuntimeError('map not written')
del tracker  # with no other reference left, destroying Slam writes the map file and frees the folder

# Later run: continue the same map. No map_path, which would delete it; attach=True maps into the loaded folder.
slam_cfg = vslam.Slam.Config(sync_mode=True, max_map_size=0)
tracker = vslam.Tracker(rig, vslam.Tracker.Mode.OdometryWithSlamOffline, odom_cfg, slam_cfg)
localized = None
for timestamp, images in sequence:
    tracker.track(timestamp, images)
    if localized is None:  # guess_pose: the rig's pose in the map at timestamp, or None with use_vpr
        localized = tracker.slam.localize_in_map('/path/to/map', timestamp, guess_pose, images, settings,
                                                 attach=True).result()
if not tracker.slam.flush_map().result():
    raise RuntimeError('map not written')
```

`Tracker.Mode.OdometryWithSlamOffline` requires `sync_mode=True` and `odom_cfg.async_sba = False`. With
`Tracker.Mode.OdometryWithSlamRealtime`, `flush_map` and `localize_in_map` queue their work for the SLAM thread, and
`request.result(timeout)` waits for it. In C++ the same calls take callbacks instead of returning a request:

```cpp
cuvslam::Slam::Config slam_cfg;
slam_cfg.sync_mode = true;  // with odom_cfg.async_sba = false, as Mode::OdometryWithSlamOffline requires
slam_cfg.max_map_size = 0;
slam_cfg.map_path = "/path/to/map";
{
  cuvslam::Tracker mapping(rig, cuvslam::Tracker::Mode::OdometryWithSlamOffline, odom_cfg, &slam_cfg);
  for (const cuvslam::Tracker::ImageSet& images : sequence) {
    mapping.Track(images);
  }
  bool flushed = false;
  mapping.GetSlam().FlushMap([&flushed](bool success) { flushed = success; });  // sync_mode: done on return
  if (!flushed) {
    throw std::runtime_error("map not written");
  }
}  // destroying Slam writes the map file and frees the folder

// Later run: no map_path; attach maps into the loaded folder
slam_cfg.map_path.clear();
cuvslam::Tracker tracker(rig, cuvslam::Tracker::Mode::OdometryWithSlamOffline, odom_cfg, &slam_cfg);
std::optional<cuvslam::Pose> localized;
for (const cuvslam::Tracker::ImageSet& images : sequence) {
  tracker.Track(images);
  if (!localized) {
    tracker.GetSlam().LocalizeInMap("/path/to/map", images[0].timestamp_ns, &guess_pose, images, settings, nullptr,
                                    [&](const cuvslam::Result<cuvslam::Pose>& result) { localized = result.data; },
                                    /*attach=*/true);
  }
}
```

Rules for a map file:

- When the session starts, it deletes `map_path` with everything in it, as `SaveMap` does with its folder. To continue
  a map, localize in it with `attach` instead. The parent folder of `map_path` must exist.
- With `attach`, the loaded folder changes as soon as `LocalizeInMap` succeeds: copy it first to keep the map as it was.
- Set `max_map_size` to 0 when mapping and in every session that loads the map. The default (300) merges keyframes
  away, map file or not, and `LocalizeInMap` refuses a map with more pose graph nodes than the session's
  `max_map_size`.
- Only after `FlushMap` succeeds, or after `Slam` is destroyed, does the folder hold a whole map that `LocalizeInMap`
  can load. The session keeps writing the folder while it maps, so copy it only after `Slam` is destroyed.
- Nothing locks a folder (there is no `lock.mdb`): while a session writes a folder, don't open it from another
  session, process or tool, and don't give two sessions the same `map_path`.
- `LocalizeInMap` refuses the folder of the session's own map file. Localizing in another folder first flushes the
  session's map file, which keeps what was mapped until then; the session then continues in the loaded map, and
  writes it to that folder only with `attach`.
- `FlushMap` and `SaveMap` report a failure only as `false`, and a failed write when `Slam` is destroyed is only
  logged; `set_verbosity(1)` (C++: `SetVerbosity(1)`) prints the reason.

The [large-scale map tutorial](https://github.com/nvidia-isaac/cuVSLAM/blob/main/examples/large_scale_map/README.md)
runs both modes on KITTI and compares their memory and disk use.

## Limits

- A map file holds at most 10 GiB. Past that, writes fail: mapping goes on with the descriptors kept in memory, but
  `FlushMap` fails, so what was mapped since the last successful `FlushMap` can't be saved.
- Reading and writing the map file adds to the SLAM workload, so SLAM is slower than with the map in memory.
- After a crash, the folder may lack what was mapped since the last `FlushMap`, and an OS crash or power loss can
  corrupt it: keep a copy of a map you can't lose.
- Map files need the `USE_LMDB` build option, which is on by default and in the wheels and release packages.

---

Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
