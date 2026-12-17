---
name: cuvslam-onboard
description: >-
  Install NVIDIA cuVSLAM, select tracking modes, and set up examples or live cameras. Do not use for existing tracking failures or trajectory export.
license: NVIDIA Community License
allowed-tools: Read Glob Grep Bash Edit Write WebFetch
metadata:
  author: Zheng Wang <zhengwang@nvidia.com>
  tags: [cuvslam, robotics, setup]
---

# cuVSLAM Onboarding

## Purpose

Build, install, and run NVIDIA cuVSLAM — CUDA-accelerated visual odometry and SLAM.

- **Repo:** https://github.com/nvidia-isaac/cuVSLAM
- **Python API docs:** https://nvidia-isaac.github.io/cuVSLAM/python/
- **C++ API docs:** https://nvidia-isaac.github.io/cuVSLAM/cpp/
- **Technical report:** https://arxiv.org/abs/2506.04359

For tracking/pose accuracy issues, see the `cuvslam-troubleshoot` skill instead.

For dataset-specific walkthroughs (EuRoC calibration, KITTI SLAM, TUM depth settings, multi-camera EDEX extraction), read `references/dataset-guides.md`.

For live camera setup (RealSense, ZED, OAK-D, Orbbec), read `references/live-cameras.md`.

---

## Paths and prerequisites

This skill can be installed separately from the product. Resolve the cuVSLAM checkout before using
`examples/`, `python/`, `docker/`, or build commands; those paths are relative to that checkout.
Read its `README.md` and the relevant example README for version-specific requirements. Bundled
`references/` paths are relative to this skill directory.

Reuse paths and authorization already supplied by the user, and prefer an existing compatible environment.
Ask for a clone, dataset, or virtual-environment destination only when it is needed and still unresolved.
For an explanation-only request, provide commands without executing installation, downloads, builds,
container launches, or tracking. This also applies to SLAM configuration examples.

---

## Inputs

Resolve the target platform, installed CUDA Toolkit major, Python version, checkout/environment paths, and the
requested example or sensor rig. Explicit user choices take precedence over defaults. If those facts are already
provided for an explanation-only question, answer directly without exploring the host environment.

## Instructions

### Requirements

- Ubuntu 22+ (x86_64 or aarch64/Jetson)
- CUDA Toolkit 12 or 13 (https://developer.nvidia.com/cuda/toolkit)
- System packages: `apt update && apt install g++ cmake git git-lfs python3-dev`
- CMake 3.19+, Python 3.10+

## 2. Install PyCuVSLAM (Quickest Path)

Pre-built wheels from https://github.com/nvidia-isaac/cuVSLAM/releases/latest:

| Target | Ubuntu | Python | Package | Arch |
|--------|--------|--------|---------|------|
| Desktop/server | 22.04 or newer | 3.10, 3.11, 3.12+ | `cuvslam-cu12`, `cuvslam-cu13` | x86_64 |
| Jetson Orin | 22.04 (JetPack 6.x) | 3.10, 3.11, 3.12+ | `cuvslam-cu12` | aarch64 |
| Jetson Thor | 24.04 (JetPack 7.x) | 3.10, 3.11, 3.12+ | `cuvslam-cu13` | aarch64 |

Only these combinations are provided; use a source build for others. Pick the wheel for the user's Python: `cp310`,
`cp311`, or `cp312-abi3` for 3.12 and later. The CUDA Toolkit major must match the package's
`cu12` or `cu13` suffix. Without a system CUDA Toolkit, install the wheel with the `cuda` extra
(`pip install "./<wheel>.whl[cuda]"`; not on Jetson Orin). Install only one cuVSLAM package per environment.
Visual place recognition (`use_vpr`, AnyLoc) also needs TensorRT 10 (`libnvinfer10`): install it separately or with the
`tensorrt` extra (not on Jetson Orin). The rest of cuVSLAM runs without it.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install cuvslam_cu12-<version>-<tags>.whl   # or cuvslam_cu13-...
pip install -r examples/requirements.txt   # rerun-sdk, numpy, etc.
python -c "import cuvslam; print(cuvslam.get_version())"
```

## 3. Build from Source

### Clone

Use the resolved checkout location as `<install-dir>`. If it already contains a cuVSLAM checkout, reuse it:

```bash
cd <install-dir>
```

Otherwise, clone into a new destination:

```bash
git clone https://github.com/nvidia-isaac/cuVSLAM.git <install-dir>
cd <install-dir>
```

### Build C++ library

```bash
cmake -S . -B build
cmake --build build --parallel $(nproc)
```

CMake options:
- `-DUSE_RERUN=ON` — enable Rerun visualization for C++ tools
- `-DCUVSLAM_BUILD_SHARED_LIB=TRUE` — build shared library (default)
- `-DUSE_CUDA=ON` — use CUDA (default)
- `-DUSE_CUNLS=ON` — enable Multisensor mode (default; requires CUDA)

### Install PyCuVSLAM from source

After building C++:

```bash
CUVSLAM_BUILD_DIR=$(pwd)/build pip install -e python/
```

**Warning:** Reinstall PyCuVSLAM after every C++ rebuild (scikit-build-core limitation).

### Build on Jetson (remote ARM)

```bash
./copy_to_remote.sh <jetson-host>
ssh <jetson-host> 'CUVSLAM_SRC_DIR="<install-dir>"; CUVSLAM_DST_DIR="$CUVSLAM_SRC_DIR/build"; export CUVSLAM_SRC_DIR CUVSLAM_DST_DIR; "$CUVSLAM_SRC_DIR/build_release.sh"'
./copy_from_remote.sh <jetson-host>
```

### Docker (with RealSense support)

```bash
# Ubuntu 22.04 + CUDA 12
docker build -f docker/Dockerfile.realsense-cu12 -t pycuvslam:realsense-cu12 .
./docker/run_docker.sh

# Ubuntu 24.04 + CUDA 13
docker build -f docker/Dockerfile.realsense-cu13 -t pycuvslam:realsense-cu13 .
./docker/run_docker.sh 24
```

Minimum drivers: CUDA 12 → driver ≥560, CUDA 13 → driver ≥580.

## 4. Tracking Modes

cuVSLAM supports these visual tracking modes:

| Mode | Enum | Use case |
|------|------|----------|
| Stereo | `OdometryMode.Multicamera` (0) | Default. Two+ synchronized cameras |
| Stereo-Inertial | `OdometryMode.Inertial` (1) | Stereo + IMU for robustness |
| Mono-Depth (RGB-D) | `OdometryMode.RGBD` (2) | Monocular + depth image |
| Monocular | `OdometryMode.Mono` (3) | Single camera (no scale) |
| Multisensor | `OdometryMode.Multisensor` (4) | At least one RGB-D camera or one overlapping camera pair, with optional IMU. Requires cuNLS and currently supports pinhole cameras only. Configure via `MultisensorSettings`. See `examples/multisensor/`. |

## 5. Run Examples — Public Datasets

### Environment setup (common to all examples)

```bash
source .venv/bin/activate    # if using venv
cd examples
pip install -r requirements.txt
```

### KITTI (Stereo Odometry) — quickest demo

Resolve `<dataset-dir>` before downloading; use an existing dataset when available.

```bash
cd examples/kitti
# Download: http://www.cvlibs.net/datasets/kitti/eval_odometry.php (grayscale, 22GB)
# Unzip so <dataset-dir>/sequences/00/image_0/*.png exists
# Symlink dataset into the example directory:
ln -s <dataset-dir> dataset
python3 track_kitti.py
```

SLAM with mapping + localization:
```bash
python3 track_kitti_slam.py     # maps, saves trajectory + map/data.mdb
```

### EuRoC (Stereo-Inertial)

Resolve `<dataset-dir>` before downloading; use an existing dataset when available.

```bash
cd examples/euroc
# Download MH_01_easy from https://doi.org/10.3929/ethz-b-000690084
# Extract mav0/ to <dataset-dir>/mav0/
ln -s <dataset-dir> dataset
cp sensor_cam0.yaml dataset/mav0/cam0/sensor_recalibrated.yaml
cp sensor_cam1.yaml dataset/mav0/cam1/sensor_recalibrated.yaml
cp sensor_imu0.yaml dataset/mav0/imu0/sensor_recalibrated.yaml
python3 track_euroc.py
```

### TUM RGB-D (Mono-Depth)

Resolve `<dataset-dir>` before downloading; use an existing dataset when available.

```bash
cd examples/tum
mkdir -p <dataset-dir>
wget https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz -O <dataset-dir>/fr3.tgz
tar -xzf <dataset-dir>/fr3.tgz -C <dataset-dir>
ln -s <dataset-dir> dataset
cp freiburg3_rig.yaml dataset/rgbd_dataset_freiburg3_long_office_household/
python3 track_tum.py
```

### Multi-Camera (Tartan Ground, 6 stereo pairs)

Follow [the Tartan Ground walkthrough](references/dataset-guides.md#tartan-ground-6-stereo-pairs)
for download, platform constraints, and replay commands.

### Multisensor (Tartan Ground, RGB-D + optional IMU)

```bash
cd examples/multisensor
pip install tartanair     # x86_64 only
python3 download_tartan.py
python3 track_multisensor_tartan.py
python3 track_multisensor_tartan.py --no-imu
```

## 6. Run Examples — Live Cameras

See `references/live-cameras.md` for detailed setup per camera.
This table lists ready-made Python examples shipped in the repository. An em dash means no
ready-made example exists; it does not mean the hardware integration is unsupported.

| Camera | Stereo | VIO | RGB-D | Multi-cam | Multisensor |
|--------|--------|-----|-------|-----------|--------------------------|
| RealSense | `run_stereo.py` | `run_vio.py` | `run_rgbd.py` | `run_multicamera.py` | `run_multisensor.py` |
| ZED | `run_stereo.py` | — | `run_rgbd.py` | — | — |
| OAK-D | `run_stereo.py` | — | — | — | — |
| Orbbec | `run_stereo.py` | — | `run_rgbd.py` | — | — |

## 7. C++ API

### EuRoC C++ example

Follow [the EuRoC C++ walkthrough](references/dataset-guides.md#euroc-mav) for build and run commands.

### C++ tools

| Tool | Purpose | Usage |
|------|---------|-------|
| `tracker` | CLI image-sequence tracking | `./bin/tracker config.cfg` |
| `cuvslam_api_launcher` | Track, save map, localize | `./bin/cuvslam_api_launcher -dataset=<edex>` |
| `undistort` | Remove lens distortion | `./bin/undistort in.png calib.edex out.png` |
| `result_visualizer` | Visualize EDEX trajectories | `python3 tools/edex/result_visualizer/result_visualizer.py result.edex` |
| `bag2edex` | Convert ROS2 bag → EDEX | `python3 bag_to_edex.py <bag> <out.edex>` |

## 8. SLAM Workflow

1. **Map:** Run tracker with SLAM config to collect map
2. **Save:** Map stored as `map/data.mdb` (LMDB)
3. **Localize:** Load saved map, provide initial pose hint, or `None` with `use_vpr` in both sessions (global
   localization, see `doc/place_recognition.md`), call `tracker.slam.localize_in_map()`

```python
odom_cfg = cuvslam.Odometry.Config(async_sba=False)  # blocking SBA for reproducibility
slam_cfg = cuvslam.Slam.Config(sync_mode=True)       # sync SLAM, same reason
# The mode must agree with both fields; the tracker rejects a mismatch instead of overriding it.
tracker = cuvslam.Tracker(cuvslam.Rig(...), cuvslam.Tracker.Mode.OdometryWithSlamOffline,
                          odom_cfg, slam_cfg)

odom_pose, slam_pose = tracker.track(...)
slam = tracker.slam

# Save map: returns a request; result() waits for it (sync mode has finished it already)
saved = slam.save_map("map/").result()
print(f"Map save {'succeeded' if saved else 'failed'}")

# Later: localize; pose_hint may be None with use_vpr in both sessions
loc_settings = cuvslam.Slam.LocalizationSettings(horizontal_search_radius=8., vertical_search_radius=2.,
                                                 horizontal_step=0.5, vertical_step=0.2, angular_step_rads=0.03)
localization = slam.localize_in_map("map/", timestamp, pose_hint, images, loc_settings)
pose = localization.result()  # in async mode, keep calling track() while waiting: see examples/kitti
if pose is not None:
    print(f"Localized pose: {pose}")
else:
    print(f"Localization failed: {localization.error_message}")
```

See `examples/kitti/track_kitti_slam.py` for the complete workflow.

## 9. Advanced Features

- **Static masks:** Crop robot body / distorted edges via `camera.border_top/bottom/left/right`
- **Dynamic masks:** Real-time segmentation masks as PyTorch GPU tensors — see `examples/kitti/track_kitti_masks.py`
- **Distortion models:** pinhole, fisheye, brown, polynomial — see `references/dataset-guides.md`
- **Debug dump:** Set `config.debug_dump_directory` to capture EDEX + images for offline analysis
- **Rerun visualization:** All Python examples use Rerun; C++ needs `-DUSE_RERUN=ON`

## 10. ROS 2 Integration

Isaac ROS cuVSLAM wraps the C++ API as a ROS 2 node:
- GitHub: https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_visual_slam
- Docs: https://nvidia-isaac-ros.github.io/concepts/visual_slam/cuvslam/index.html
- Supports Humble on Jetson (JetPack 6.1/6.2) and x86_64 (Ubuntu 22.04+)

## Output Format

For setup advice, identify the compatible package/mode and give install plus import/version verification commands.
For executed setup, report the environment path, observed product version, command result, and example output.

## Examples

- “Which wheel fits Python 3.12 and CUDA 13 on x86_64?” → choose the `cu13`, `cp312-abi3`, `x86_64` release
  asset and show the virtual-environment install and `cuvslam.get_version()` verification commands above.
- For dataset walkthroughs, load only the matching section of `references/dataset-guides.md`.

## Troubleshooting

If import fails after a C++ rebuild, reinstall the Python binding against that build. For persistent build or
tracking failures, use `cuvslam-troubleshoot` if available, carrying forward the exact error and environment.

## Limitations

Wheel availability and camera examples depend on the product release. Read its README before selecting an asset.
Use `cuvslam-trajectory` for a recorded-data trajectory deliverable; explanation-only tasks do not verify a runtime.
