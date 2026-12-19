# Test util to track, save map, localize using cuvslam API

## Basic Usage

### Odometry Only

To track and save odometry poses:
```bash
./bin/cuvslam_api_launcher -edex=<edex file> -print_odom_poses=<path>
```

### Odometry + SLAM

To enable SLAM and save both odometry and SLAM poses:
```bash
./bin/cuvslam_api_launcher -edex=<edex file> -print_odom_poses=<path> -print_slam_poses=<path> --enable_slam
```

`--enable_slam` also turns on `odometry.enable_observations_export` and `odometry.enable_landmarks_export`, which SLAM
reads.

### Multisensor

Multisensor mode needs a cuNLS build (`-DUSE_CUNLS=ON`). List the cameras that supply depth; IMU fusion turns on
automatically when the edex has an IMU:
```bash
./bin/cuvslam_api_launcher -edex=<edex file> --set odometry.odometry_mode=multisensor \
  --set "odometry.multisensor_settings.depth_camera_ids=[0,1]" --set odometry.multisensor_settings.depth_scale_factor=1000
```

### Profiling

Configure with `-DUSE_NVTX=ON` and switch the domains you need to `Enable` in `libs/profiler/profiler_enable.h`.
The launcher marks every `Odometry::Track` and `Slam::Track` call with an NVTX range in the `Launcher` domain.

### Save Map

To save a SLAM map:
```bash
./bin/cuvslam_api_launcher -edex=<edex file> -output_map=<map dir> --enable_slam
```

To localize in map:
```bash
./bin/cuvslam_api_launcher -edex=<edex file> -loc_input_map=<map dir> -loc_input_hints=<hint file> -print_loc_poses=<path> --enable_slam
```

Additional flags with default values:
`-loc_start_frame=0 -loc_retries=0 -loc_hint_noise=0.0 -localize_forever=false -localize_wait=false -loc_random_rot=false -print_nan_on_failure=false`

Hint file rows format: `timestamp x y z [optional quaternion]`
Float timestamps in seconds and int timestamps in ns are supported. Hints must be sorted by timestamps.
To localize, the util will use the latest hint not later than current frame.

## Parameters

`--profile FILE` and `--set key=value` set parameters, such as `--set odometry.sba.num_sba_iterations=5`; both repeat.
They apply after the tool's defaults `odometry.sba.async=false` and `odometry.rgbd_settings.depth_camera_id=0` and the
EDEX header's optional `"params"` object.
`--help-params` lists the parameters, and `--help-params=odometry.sba` those whose keys start with `odometry.sba`.

# Run tracker on EuRoC MAV Dataset (OBSOLETE)

```shell script
download.sh # Download .bag files

# Install requirements
sudo apt install python-cv-bridge python-opencv python-rosbag

# You should set CUVSLAM_DATASETS environment variable and
# create $CUVSLAM_DATASETS/euroc folder, then run export:
python3 extract_bag.py

# Run tracker
source cuvslam_vars.sh
./bin/cuvslam_api_launcher -edex=$CUVSLAM_DATASETS/euroc/MH_01_easy/stereo.edex

```
