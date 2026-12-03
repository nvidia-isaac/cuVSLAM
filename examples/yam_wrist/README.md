# Tutorial: Tracking YAM Manipulator Wrist Cameras

This example tracks the wrist stereo camera of a YAM manipulator (left or right arm) in the simulated
`yam_flat_boxes_stereo` pick-and-place recording with PyCuVSLAM stereo odometry and SLAM, and shows the result in
[Rerun](https://rerun.io). Ground-truth camera poses from the recording are overlaid and used for accuracy metrics.

The recording provides, per arm, a rectified 640x480 stereo pair (`<arm>_wrist_left_camera.mp4`,
`<arm>_wrist_right_camera.mp4`, 5 cm baseline, 30 FPS, 721 frames) and a fixed top stereo pair
(`top_{left,right}_camera.mp4`), plus `calibration.json`, `timestamps.npy` and `left_eye_poses.npz` (ground truth for
the left eye of each pair).

## Running

```bash
pip install -r ../requirements.txt
python track_yam_wrist.py --data <path>/yam_flat_boxes_stereo/recording               # left arm
python track_yam_wrist.py --data <path>/yam_flat_boxes_stereo/recording --arm right   # right arm
python track_yam_wrist.py --data <path>/yam_flat_boxes_stereo/recording --arm top     # fixed top camera
```

`--save-map DIR` also saves the SLAM map (plus `alignment.json` with the table alignment of its world frame).

Add `--save run.rrd` to record instead of opening the viewer. The run prints ATE (raw, SE(3)- and Sim(3)-aligned),
final drift, the number of frames where tracking was lost and statistics of the 3D landmarks PnP could use per frame.
It writes no output files.

## What the example does

- **Gripper mask.** The held object moves with the camera, so a static mask excludes the bottom-right image corner
  (`--mask-br`, `--mask-br-h`; default x >= 50 %, y >= 40 %). `--mask-frames START,END` applies it only on a frame
  range (right arm default `57,302`, left arm all frames).
- **Table-aligned start.** A first pass runs odometry on the first `--plane-frames` frames (30), RANSAC-fits the plane
  supported by most landmarks (the table) and puts the resulting rotation into both cameras' `rig_from_camera`. Odometry
  starts at identity, so its world frame begins with Y pointing down along the table normal. The rig origin stays at
  the left camera because the SLAM landmark spatial index is queried around the rig origin. Rerun and the trajectory
  files shift the world so the table is at y = 0.
- **Scene bounds.** `Odometry.Config.landmark_bounds` drops new landmarks outside a workspace box right after
  triangulation (`--bounds`, given in the table frame; default 1 cm below to 30 cm above the table, +-1 m around the
  start camera; `--no-bounds` to disable).
- **Minimum PnP landmarks.** `Odometry.Config.min_pnp_landmarks` (`--min-pnp-landmarks`, default 19) makes a frame
  whose PnP matches fewer 3D landmarks report tracking lost instead of returning a poorly constrained pose.
- **SLAM** runs in synchronous (offline) mode with an 8 cm landmark spatial index cell (`--cell-size`).

## Results on `yam_flat_boxes_stereo`

| Arm | Lost frames | ATE SE(3) | Final error | Loop closures |
| --- | --- | --- | --- | --- |
| left (defaults) | 0 / 721 | 0.40 cm (SLAM), 0.57 cm (odometry) | 0.58 cm (0.19 % of path) | 4 |
| right (defaults) | 24 / 721 | 1.31 cm | 1.90 cm (0.77 % of path) | 0 |
| top (fixed camera, no mask) | 0 / 721 | 0.03 cm (raw, static) | 0.03 cm, 0.03 deg | 0 |

The right wrist camera spends frames ~250-300 inside a textureless bin while placing an object. There, only a handful
of landmarks are available to PnP; the minimum-landmark check turns those frames into reported tracking losses instead
of large wrong motions (without it the right arm reaches 8.2 cm ATE). The right arm's mask range was tuned on this
recording and is not expected to transfer to other recordings as is.

## Multi-camera map merging experiment

Maps the left wrist, top and right wrist cameras independently (headless, no Rerun), aligns the maps with FPFH + RANSAC
and ICP on the landmarks stored in the map databases, merges them into one LMDB map and shows it in Rerun.

```bash
pip install open3d   # FPFH + RANSAC in align_maps.py (the maps are read by the native map_extractor, no LMDB package)
cmake --build <build> --target map_extractor map_merger
export CUVSLAM_MAP_EXTRACTOR=<build>/bin/map_extractor

# 1. one SLAM map per camera: <out>/{left,top,right}/data.mdb (Slam.save_map), alignment.json, trajectory.json
python track_yam_maps.py --data <recording> --out maps
# 2. ref_from_map per map (first map = reference) -> merge config; --data also prints the error vs ground truth
python align_maps.py --maps maps/top maps/left maps/right --out maps/merge.json --max-yaw-deg 30 \
    --data <recording> --gt-out maps/merge_gt.json
# 3. merge the maps (pose graphs, landmarks, descriptors, hypothesis) into one new LMDB map
<build>/bin/map_merger --config=maps/merge.json --out=maps/merged
# 4. view any LMDB map (a merged one is coloured per source map)
python view_map.py --map maps/merged            # or --save merged.rrd
```

- **`track_yam_maps.py`** uses the settings of `track_yam_wrist.py` (gripper mask, table-aligned start, scene bounds,
  minimum PnP landmarks) without any visualization and writes each SLAM map through `Slam.save_map`.
- **`map_extractor`** (`tools/map_extractor`) is the native reader of the database: it opens the LMDB with the library's
  own code and dumps keyframe poses, pose graph edges and landmark world positions. `map_io.py` wraps it.
- **`align_maps.py`** normalizes every landmark cloud to its table plane (gravity, tilt and height), removes the plane
  landmarks (they carry no yaw), proposes initial poses with FPFH + RANSAC (Open3D) and from a yaw grid, refines each by
  yaw-constrained trimmed ICP, and keeps the one with the most mutual nearest-neighbour landmark pairs. `--max-yaw-deg`
  is an optional prior for cameras that start with a similar heading.
- **`tools/map_merger`** appends the maps into a new database. Everything the format stores is copied: keyframes
  (info, landmark lists, merged keyframe transforms), edges (transform, covariance, statistic), landmark observations
  (keyframe-space coordinates, eye points, probes), descriptors, and the pose graph hypothesis. Each map's keyframe poses
  are moved by its 4x4 `ref_from_map`; keyframe-space landmark data does not change by that. Keyframe, edge and landmark
  ids are shifted, the spatial cells are rebuilt from the moved poses, and (`--link_maps`) one loose edge per extra map
  joins its nearest keyframe to the first map's. It uses the new `PoseGraph::AppendFrom` and `LSIGrid::AppendFrom`
  (tests in `libs/slam/test/map_append_test.cpp`) and writes `merge_info.json` next to the database.

### Localizing in the merged map

```bash
# frame 0 of each camera is localized in the merged map (guess = ground truth pose), then tracking goes on; all
# cameras run in lockstep and draw into one Rerun recording (--save run.rrd to record instead of opening the viewer)
python track_localized.py --data <recording> --map maps/merged --merge-config maps/merge_gt.json --arms top,left,right
# localize every frame of one camera independently and print success rate / error statistics (CSV with --out)
python localize_in_map_frames.py --data <recording> --map maps/merged --merge-config maps/merge_gt.json --arm left
```

`track_localized.py` draws the merged map (landmarks per source map; keyframes and pose graph start hidden), a 1 cm grid
in the table plane, each camera's ground truth and SLAM path, its image with the 2D observations and, as white points,
the 3D landmarks of those observations (wrist cameras). `merge_gt.json` is the merge config with ground-truth
transforms (`align_maps.py --gt-out`); with it, frame 0 of every camera localizes at once and the SLAM poses stay within
0.03 cm (top), 0.8 cm (left) and 2.2 cm (right, 24 frames lost in the bin) RMSE of the ground truth.

### Results on `yam_flat_boxes_stereo`

| Step | Result |
| --- | --- |
| Maps | left 39 keyframes / 2178 landmarks, top 5 / 571, right 68 / 3189 (ATE as in the table above) |
| Merge (ground-truth transforms) | 112 keyframes, 5938 landmarks, 115 edges; landmark and keyframe positions equal `ref_from_map @ original` to 2e-7 m; cuVSLAM `localize_in_map` on the merged map gives 0.06 - 0.5 cm pose error for frames of all three cameras |
| Alignment, left -> top (yaw prior 30 deg) | 0.97 deg, 0.83 cm |
| Alignment, right -> top (yaw prior 30 deg) | 8.9 deg, 23 cm: **not reliable** |
| Alignment without yaw prior | fails for both (the best-scoring candidate is wrong) |

Geometry alone does not constrain the alignment well here: each camera triangulates different feature points, mostly on
the table plane, and the true alignment has only about 30 mutual landmark pairs within 1.5 cm (18 between the two wrist
maps), no more than wrong candidates reach. FPFH + RANSAC on these sparse clouds did not find the true pose on its own.
Descriptor matches between the maps' landmarks would give far better correspondences than geometry; they are stored in
the databases but not used by this experiment.
