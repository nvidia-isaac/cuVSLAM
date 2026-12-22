# cuVSLAM: CUDA-Accelerated Visual Odometry and Mapping

![Demo](examples/assets/tutorial_multicamera_edex.gif)


### [Latest release](https://github.com/nvidia-isaac/cuVSLAM/releases/latest) | [ArXiv paper](https://www.arxiv.org/abs/2506.04359) | [Python API](https://nvidia-isaac.github.io/cuVSLAM/python/) | [C++ API](https://nvidia-isaac.github.io/cuVSLAM/cpp/) | [ROS2](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_visual_slam)

## Overview

cuVSLAM is the library by NVIDIA, providing visual odometry in several sensor modes and simultaneous localization and mapping (SLAM) capabilities, including [visual global localization](#visual-global-localization) in a saved map without a guess pose. Leveraging CUDA acceleration and a rich set of features, cuVSLAM delivers highly accurate, computationally efficient, real-time performance.

**cuVSLAM works out of the box.** All internal algorithms use carefully engineered defaults or adapt automatically to the environment and motion profile — no parameter tuning is required or expected.

![Overview](examples/assets/pycuvslam_overview.jpg)

## Table of Contents

- [Odometry, SLAM, and Tracker](#odometry-slam-and-tracker)
- [Odometry modes](#odometry-modes)
- [Visual global localization](#visual-global-localization)
- [Large-scale maps](#large-scale-maps)
- [Using cuVSLAM](#using-cuvslam)
- [Performance](#performance)
- [Install PyCuVSLAM](#install-pycuvslam)
- [Build cuVSLAM](#build-cuvslam)
- [FAQ](#faq)
- [Development](DEVELOPMENT.md)
- [Agent Skills](#agent-skills)
- [Feedback](#feedback)
- [License](#license)
- [Citation](#citation)

# Odometry, SLAM, and Tracker

Odometry and SLAM serve different use cases. A robot can use both at the same time.

- Use **odometry** for sensor fusion, ego-motion estimation, and steering. It gives a smooth estimate of how the robot
  moves, but drifts over time.
- Use **SLAM** to build a map and plan routes to goals on it. When the robot recognizes a place it has visited before
  (loop closure), SLAM can correct drift and make the estimated position jump on the map.

`Tracker` is a simple wrapper that makes it easy to use odometry and SLAM together. It runs odometry and, in the
`OdometryWithSlam*` modes, SLAM on top of it, and returns both poses. `Realtime` modes run bundle adjustment and SLAM on
background threads; `Offline` modes run everything in the calling thread and are reproducible
([required settings](TROUBLESHOOTING.md#use-blocking-single-thread-execution-mode)).

# Odometry modes

Odometry supports several modes selected via `Odometry::Config::odometry_mode` (C++) /
`cuvslam.Odometry.OdometryMode` (Python). Modes differ in which sensors they require, which ones they can additionally
fuse, and how they handle scale. Pick the mode that matches the most informative sensor set on your rig:

| Mode | Required sensors | Optional sensors | Mode-specific settings | When to use |
|------|------------------|------------------|------------------------|-------------|
| `Mono` | 1 camera | — | — | Single-camera odometry; cheapest setup but scale-ambiguous. |
| `RGBD` | 1 RGB-D camera (aligned RGB + depth) | — | `RGBDSettings` | Single depth-aligned camera (e.g. RealSense, TUM RGB-D). |
| `Multicamera` | ≥2 cameras with at least one overlapping pair (a stereo pair) | up to 32 cameras total | — | Stereo or multi-stereo rigs. Most accurate purely-visual mode. |
| `Inertial` | 1 stereo pair + 1 IMU | — | — | Stereo VIO. Adds robustness to brief visual failures. |
| `Multisensor` | ≥1 RGB-D camera **or** ≥1 overlapping camera pair; cuNLS-enabled build | Additional cameras with or without depth, 0 or 1 IMU | `MultisensorSettings` | Mixed rigs of cameras with and without depth (grayscale or RGB), with optional IMU, including one RGB-D camera with IMU. |

Notes:
- `Multisensor` is the only mode that requires a cuNLS-enabled build — see
  [cuNLS](#cunls). All other modes work with the default build.
- IMU fusion is available in `Inertial` (always on) and `Multisensor` (auto-enabled when
  `Rig::imus` is non-empty).
- For a runnable Multisensor walkthrough on a multi-RGB-D + IMU rig, see
  [examples/multisensor/](examples/multisensor/README.md). For the full per-field API reference, see the
  [C++](https://nvidia-isaac.github.io/cuVSLAM/cpp/) or
  [Python](https://nvidia-isaac.github.io/cuVSLAM/python/) docs.

## Multisensor mode

Cameras can provide grayscale or RGB images, each with or without an aligned depth image. Metric scale must come
from at least one depth camera or from a camera pair whose fields of view overlap according to the rig calibration,
so a single camera without depth, or cameras without depth that do not overlap, are rejected at construction.
RGB-D cameras must use the pinhole model; cameras without depth support every distortion model.

# Visual global localization

Global localization finds the robot in a saved map without a guess pose, using visual place recognition (VPR).
Loop closure answers "have I drifted?" and, by default, needs a pose to search around. VPR answers "which mapped place
does this look like?" from a single image and no pose at all. That is what a **kidnapped robot** needs: a robot
switched on inside a map it has never localized in, or picked up mid-run and put down elsewhere, has no guess pose to
search around.

`Slam` keeps a place recognition map alongside the pose graph: one frame per pose graph node, saved with the SLAM
map. A match returns the matched node's current pose, which includes later corrections from loop closures and pose
graph optimization, not the drift present when the frame was mapped. Resolving a kidnapping is `LocalizeInMap`'s job:
called without a guess pose, it takes candidate places from the saved map's place recognition map and verifies them
against that map's landmarks, instead of searching a grid around a guess the robot does not have.

Place recognition runs [AnyLoc](https://anyloc.github.io/) on the GPU, from a TensorRT engine that
[models/anyloc](models/anyloc/README.md) builds: DINOv2 (ViT-S/14) describes each keyframe's image, scaled to 322x322,
with one feature per 14x14 patch, and VLAD pools them over 32 clusters into one descriptor. A query compares the
frame's descriptor with every mapped one by cosine similarity, and `LocalizeInMap` verifies up to five of the closest
places with PnP against the map's landmarks. On an RTX 4090 AnyLoc takes about 0.5 ms per image, and a query of a
300-frame map 3 to 5 ms; without `sync_mode` both run on the SLAM thread, so odometry does not wait for them.
Both APIs expose it the same way:

| Task | C++ (`cuvslam::Slam`) | Python (`cuvslam.Slam`) |
|------|-----------------------|-------------------------|
| Turn it on | `Config::use_vpr = true` and `VprSettings::model_path` | `Config(use_vpr=True, vpr_settings=VprSettings(model_path=...))` |
| Ask where a frame was taken | `RecognizePlaceByFrame` | `recognize_place_by_frame` |
| Save it with the SLAM map | `SaveMap` | `save_map` |
| Localize in a saved map without a guess pose | `LocalizeInMap` with no `guess_pose` | `localize_in_map(..., guess_pose=None)` |
| Close loops from it | `Config::loop_closure_mode = LoopClosureMode::VPR` | `Config(loop_closure_mode=LoopClosureMode.VPR)` |
| Share one vocabulary across sessions | `cuvslam::VprVocabularyBuilder`, `VprSettings::vocabulary_path` | `cuvslam.VprVocabularyBuilder`, `VprSettings(vocabulary_path=...)` |

[doc/place_recognition.md](doc/place_recognition.md) walks through a mapping run and a localizing run in Python and
C++, explains how it closes loops, and how to evaluate it with `cuvslam_vpr_reporter`;
[examples/kitti](examples/kitti/README.md#global-localization-without-a-guess-pose) runs it on KITTI,
[examples/vpr/coda](examples/vpr/coda/README.md) on CODa, and
[examples/vpr/realsense](examples/vpr/realsense/README.md) on a live RealSense camera.

`cuvslam.build_anyloc_engine(path)` or `anyloc_engine_builder` builds the engine
([models/anyloc](models/anyloc/README.md)). From the command line, `cuvslam_tracker --use_slam true --use_vpr true`
maps with place recognition, `cuvslam_vpr_vocabulary` fits a vocabulary, and `cuvslam_vpr_reporter` measures
recognition ([tools/python_tools](tools/python_tools/README.md#visual-place-recognition)).

# Large-scale maps

Large maps don't have to fit in memory whole or be built in a single run. In connected mode, enabled with
`Slam::Config::map_path` (Python: `Slam.Config.map_path`), cuVSLAM keeps the map in a memory-mapped LMDB database on
disk: the session reads landmarks from it only as it needs them, and the operating system caches the file in free
memory, making the most of the memory the robot has. A big map opens without being loaded whole, and later runs attach
to it with `LocalizeInMap` and keep extending it. [doc/large_scale_map.md](doc/large_scale_map.md) shows how it works,
how to use it, and its limits.

# Using cuVSLAM

The quickest way to get started is to [install PyCuVSLAM from a pre-built wheel](#install-from-wheels)
and explore the [examples](examples/).

For experimental offline editing of saved SLAM maps through NVIDIA NeMo Agent
Toolkit's MCP server, see [Offline map repair](tools/python_tools/cuvslam_tools/offline_map_repair/README.md).
The guide covers map inspection, replay-based repair, maintenance, and native
relocalization checks for the supported map serialization.

## ROS2 Support

To use cuVSLAM in a ROS2 environment:
* [Isaac ROS cuVSLAM GitHub](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_visual_slam)
* [Isaac ROS cuVSLAM Documentation](https://nvidia-isaac-ros.github.io/concepts/visual_slam/cuvslam/index.html)
* [Isaac ROS cuVSLAM User Manual](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_visual_slam/isaac_ros_visual_slam/index.html)

## cuVSLAM Documentation

- [cuVSLAM Technical Report](https://www.arxiv.org/abs/2506.04359)
- [PyCuVSLAM API Documentation](https://nvidia-isaac.github.io/cuVSLAM/python/)
- [cuVSLAM C++ API Documentation](https://nvidia-isaac.github.io/cuVSLAM/cpp/)
- Version-matched offline API documentation is available as `cuvslam-docs-<version>.tar.gz` on the
  [latest release](https://github.com/nvidia-isaac/cuVSLAM/releases/latest). Extract it and open
  `python/index.html` or `cpp/index.html`.

# Performance

cuVSLAM is a highly optimized library validated across numerous public datasets and popular robotic camera setups. For detailed benchmarking and validation results, please refer to our [technical report](https://arxiv.org/html/2506.04359v3#S3).

<img src="examples/assets/cuvslam_performance.png" alt="cuVSLAM performance" width="800" />

The accuracy and robustness of cuVSLAM can be influenced by several factors. If you experience performance issues, please check your system against these common causes:

- **Hardware Overload**: Hardware overload can negatively impact visual tracking, resulting in dropped frames or insufficient computational resources for cuVSLAM. Disable intensive visualization or image-saving operations to improve performance. For expected performance metrics on Jetson embedded platforms, see our [technical report](https://arxiv.org/html/2506.04359v3#A1.F13)

- **Intrinsic and Extrinsic Calibration**: Accurate camera calibration is crucial. Ensure your calibration parameters are precise. For more details, refer to our guide on [image undistortion](examples/euroc/README.md#distortion-models). If you're new to calibration, consider working with [experienced vendors](https://nvidia-isaac-ros.github.io/v/release-3.2/getting_started/hardware_setup/sensors/amr_extrinsic_calibration.html#extrinsic-calibration-of-sensors-in-custom-locations)

- **Synchronization and Timestamps**: Accurate synchronization significantly impacts cuVSLAM performance. Make sure multi-camera images are captured simultaneously—ideally through hardware synchronization—and verify correct relative timestamps across cameras. Refer to our [multi-camera hardware assembly guide](examples/realsense/multicamera_hardware_assembly.md) for building a rig with synchronized RealSense cameras. Each `track()` call must carry images captured at one instant (within 1 ms); cycling through cameras or camera groups across calls is not supported. Unsynchronized cameras are not supported either; see [Cameras that are not synchronized with each other](TROUBLESHOOTING.md#cameras-that-are-not-synchronized-with-each-other) for workarounds such as one tracker per camera

- **Frame Rate**: Frame rate significantly affects performance. The ideal frame rate depends on translational and rotational velocities. Typically, 30 FPS is suitable for most "human-speed" motions. Adjust accordingly for faster movements

- **Resolution**: Image resolution matters. VGA resolution or higher is recommended. cuVSLAM efficiently handles relatively high-resolution images due to CUDA acceleration

- **Image Quality**: Ensure good image quality by using suitable lenses, correct exposure, and proper white balance to avoid clipping large image regions. For significant distortion or external objects within the camera's field of view, please refer to our guide on [static masking](examples/kitti/README.md#static-masks)

- **Motion Blur**: Excessive motion blur can negatively impact tracking. Ensure that exposure times are short enough to minimize motion blur. If avoiding motion blur isn't feasible, consider increasing the frame rate or try the following [Mono-Depth](examples/realsense/README.md#running-monocular-depth-visual-odometry) or [Stereo Inertial](examples/realsense/README.md#running-stereo-inertial-odometry) odometry modes

See [Troubleshooting](#troubleshooting)

# Install PyCuVSLAM

PyCuVSLAM is the Python wrapper (bindings) for the cuVSLAM library.

## Install from Wheels

Pre-built wheels are available on the [cuVSLAM releases page](https://github.com/nvidia-isaac/cuVSLAM/releases)
for the following configurations:

| Target | Ubuntu | Python | Package | Architecture |
|--------|--------|--------|---------|--------------|
| Desktop/server | 22.04 or newer | 3.10, 3.11, 3.12+ | `cuvslam-cu12`, `cuvslam-cu13` | x86_64 |
| Jetson Orin | 22.04 (JetPack 6.x) | 3.10, 3.11, 3.12+ | `cuvslam-cu12` | aarch64 |
| Jetson Thor | 24.04 (JetPack 7.x) | 3.10, 3.11, 3.12+ | `cuvslam-cu13` | aarch64 |

Only the combinations listed above are provided as pre-built wheels. Their Python tags are `cp310`, `cp311` and
`cp312-abi3`; the last uses Python's stable ABI and works with Python 3.12 and later. Other Python, CUDA, or Jetson
combinations require an [installation from source](#install-from-source).

**Prerequisite**: the wheels use cuBLAS, cuSOLVER and cuSPARSE from [CUDA Toolkit](https://developer.nvidia.com/cuda/toolkit)
12 or 13, matching the package's `cu12` or `cu13` suffix. They come from either:

* a system CUDA Toolkit install, or
* NVIDIA's CUDA Toolkit wheels, installed with the `cuda` extra (x86_64 and Jetson Thor; Jetson Orin uses the CUDA
  Toolkit from JetPack). When installed, they take precedence over a system CUDA Toolkit, unless another module has
  already loaded these libraries.

Visual place recognition (`use_vpr`, AnyLoc) also needs TensorRT 10 (`libnvinfer10`, and `libnvonnxparsers10` to build
the engine), not included in the wheels. The rest of cuVSLAM runs without it. Install it separately, or with the
`tensorrt` extra (x86_64 and Jetson Thor). Then build the AnyLoc engine for your GPU once with
`cuvslam.build_anyloc_engine(path)`. It downloads the DINOv2 model and exports it first, with the
[uv](https://docs.astral.sh/uv/) the wheels depend on, which takes network access and curl
([models/anyloc](models/anyloc/README.md#an-engine-belongs-to-one-gpu-architecture-and-one-tensorrt)).

Official wheels include cuNLS support for `Multisensor` mode; no separate cuNLS installation is required.

To install:

1. Create and activate a virtual environment. The [examples](examples/README.md) and
   [`cuvslam-tools`](tools/python_tools/README.md) need Python 3.12 to 3.14: the last Pillow release for Python 3.10
   has unfixed vulnerabilities, and current NumPy and SciPy releases need 3.12.
   [uv](https://docs.astral.sh/uv/getting-started/installation/) uses an installed Python from that range and
   downloads one where there is none, as on Ubuntu 22.04 and so JetPack 6 on Jetson Orin:

   ```bash
   uv venv --seed --python '>=3.12,<3.15' .venv
   source .venv/bin/activate
   ```

   To use only the `cuvslam` module from the system Python 3.10, for example next to ROS 2 Humble, create the
   environment with `python3 -m venv` instead, use the `cp310` wheel, and run `pip` where the steps below run
   `uv pip`.
2. Go to the [latest release](https://github.com/nvidia-isaac/cuVSLAM/releases/latest).
3. Download the wheel matching the table above and the environment's Python: `cp312-abi3` in the uv environment. Pick
   `cu12` or `cu13` for your CUDA Toolkit; on Jetson, Orin uses `cu12` and Thor uses `cu13`.
4. Install with pip, from the folder you downloaded the wheel to or with its full path:

   ```bash
   uv pip install cuvslam_cu12-*.whl                         # with a system CUDA Toolkit; or cuvslam_cu13-*.whl
   uv pip install "./cuvslam_cu12-<version>-<tags>.whl[cuda]" # with CUDA Toolkit wheels from PyPI
   ```

5. For the examples, get the repository and install their requirements:

   ```bash
   git clone https://github.com/nvidia-isaac/cuVSLAM.git && cd cuVSLAM
   uv pip install --require-hashes -r examples/requirements.txt
   ```

Install only one of `cuvslam-cu12` and `cuvslam-cu13` in an environment: both provide the `cuvslam` module, and
`import cuvslam` warns if more than one cuVSLAM package is installed.

If a pre-built wheel is not available for your system, see [Install from Source](#install-from-source) below.

## Install from Source

*Note*: cuVSLAM must be [built](#build-cuvslam) before installing from source.

To install PyCuVSLAM from repository (virtual environment is recommended):

```bash
CUVSLAM_BUILD_DIR=<path-to-cuvslam-build> pip install python/
```
`CUVSLAM_BUILD_DIR` is required for build script to find `libcuvslam.so`.
**Warning**: Due to scikit-build-core limitations, bindings must be reinstalled after rebuilding libcuvslam.

# Build cuVSLAM

## Pre-built Libraries

Pre-built C++ SDK archives are available on the
[latest release](https://github.com/nvidia-isaac/cuVSLAM/releases/latest):

| Target | Ubuntu | CUDA | Archive slug |
|--------|--------|------|--------------|
| Desktop/server | 22.04 or 24.04 | 12.6.3 or 13.2.0 | `x86_64-cuda<version>-ubuntu<version>` |
| Jetson Orin | 22.04 (JetPack 6.x) | 12.6.3 | `orin-cuda12.6.3-ubuntu22.04` |
| Jetson Thor | 24.04 (JetPack 7.x) | 13.0.1 | `thor-cuda13.0.1-ubuntu24.04` |

The desktop/server row represents four archives covering both Ubuntu versions with both listed CUDA versions. Select
the archive matching your target, Ubuntu version, and CUDA version. Each archive contains `bin/libcuvslam.so`,
`bin/cuvslam_api_launcher`, the public headers under `include/cuvslam/`, and the
[AnyLoc engine](models/anyloc/README.md) builder `bin/anyloc_engine_builder` with
`share/cuvslam/anyloc/build_anyloc_engine.sh`, which downloads and exports the model the builder needs.

For Python usage, [pre-built wheels](#install-from-wheels) are the recommended approach.

## Building from Source

### Requirements

* Ubuntu 22+ (22.04 & 24.04 tested) x86_64/aarch64 (Desktop/Laptop & [Nvidia Jetson Orin/Thor](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/))
* [CUDA Toolkit 12.6 or later](https://developer.nvidia.com/cuda/toolkit) for the default `USE_CUNLS=ON` build, [Jetpack 6.1/6.2/7.0/7.1](https://docs.nvidia.com/jetson/)
    * Older CUDA 12 versions require configuring with `-DUSE_CUNLS=OFF` (see [cuNLS](#cunls)).
* [TensorRT 8.6+](https://developer.nvidia.com/tensorrt), unless configured with `-DUSE_TENSORRT=OFF`
* A GPU, network access and [uv](https://docs.astral.sh/uv/) to build the [AnyLoc engine](models/anyloc/README.md),
  unless configured with `-DCUVSLAM_BUILD_ANYLOC_ENGINE=OFF`
* `apt update && apt install g++ cmake git git-lfs python3-dev python3-venv`
    * git + git-lfs to clone this repository
    * CMake 3.19+, gcc
    * Python 3.10+ for the Python bindings; 3.12 to 3.14 for the examples and tools

### Build on local x86

In the repository root build C++ code using one of two ways:
1. Build manually:
```
cmake -S . -B build
cmake --build build --parallel $(nproc)
```
With CMake 4.x, add `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` during configure if an external dependency reports that
compatibility with CMake < 3.5 has been removed:
```
cmake -S . -B build -DCMAKE_POLICY_VERSION_MINIMUM=3.5
```
2. Set source & build paths for `build_release.sh` and run it.

   **Important**: Before running `build_release.sh` set paths using one of the options:
   1. Set paths in `~/.bashrc` (or equivalent shell login script), which will be useful when switching between cuvslam branches:
      ```bash
      export CUVSLAM_SRC_DIR=<path-to-cuvslam-src>
      export CUVSLAM_DST_DIR=<path-to-cuvslam-build>
      ```
   2. Update SRC & DST paths in `build_release.sh`

### CMake options

All flags have defaults; override with `-DFLAG=VALUE`.

| Flag | Default | Purpose |
|------|---------|---------|
| `USE_CUDA` | ON | CUDA acceleration |
| `USE_CUNLS` | AUTO | cuNLS (CUDA nonlinear least squares); requires `USE_CUDA` |
| `USE_LMDB` | ON | LMDB map database |
| `USE_RERUN` | OFF | Rerun SDK visualization |
| `USE_NVTX` | OFF | NVIDIA NVTX profiling |
| `USE_TENSORRT` | AUTO | AnyLoc place recognition backend; requires `USE_CUDA` and TensorRT 8.6+ |

`AUTO` follows `USE_CUDA`, so `-DUSE_CUDA=OFF` alone also turns off cuNLS and TensorRT. Setting either to `ON` with
`USE_CUDA=OFF` is a configure error. A build directory configured before `AUTO` was introduced has both cached as
`ON`: to turn off CUDA there, also pass `-DUSE_CUNLS=AUTO -DUSE_TENSORRT=AUTO`, or use a fresh build directory.

Build types: `Release` (default), `Debug`, `RelWithDebInfo`, `MinSizeRel`. Do not mix types in the same build directory.

### cuNLS

**cuNLS** (CUDA nonlinear least squares) is enabled by default in CUDA builds and is built from
source via `FetchContent`, like the other external dependencies — no separate install or path is
required. The source is pinned in `cmake/ext/cunls.cmake`, and spdlog is shared with cuVSLAM.
cuVSLAM uses cuNLS's DenseQR solver and builds with the optional cuDSS backend disabled, so no
cuDSS archive, library, or runtime package is required. A network connection and CUDA Toolkit 12.6
or later are required for the default `USE_CUNLS=ON` build. The resulting static cuNLS archive is
bundled into `libcuvslam`.

cuNLS source and license information are published in the
[nvidia-isaac/cuNLS repository](https://github.com/nvidia-isaac/cuNLS). Release wheels and C++ packages built with the
default configuration include cuNLS support and do not require a separate runtime package.

cuNLS requires `USE_CUDA=ON`. To build from source with older CUDA versions, configure with
`-DUSE_CUNLS=OFF`. This disables cuNLS and the `Multisensor` odometry mode that depends on it.

### Build on Jetson (aarch64)

JetPack only ships CUDA runtime libraries by default. Install the dev packages on the Jetson before building:
```bash
# JetPack 6.x (CUDA 12)
sudo apt-get install libcublas-dev-12-6 libcusolver-dev-12-6
# JetPack 7.x (CUDA 13)
sudo apt-get install libcublas-dev-13-0 libcusolver-dev-13-0
```

For building natively, follow the same steps as [Build on local x86](#build-on-local-x86).
For building remotely via SSH:
```bash
./copy_to_remote.sh <jetson-host>
ssh <jetson-host> 'export CUVSLAM_SRC_DIR=~/cuvslam/src CUVSLAM_DST_DIR=~/cuvslam/build && ~/cuvslam/src/build_release.sh [options]'
./copy_from_remote.sh <jetson-host>
```

To speed up the build, target your specific GPU architecture instead of building for all, e.g.:
```bash
./build_release.sh --cuda_arch=87   # 87 for Orin Nano/NX/AGX
```
Omit `--cuda_arch` to build for all architectures (default). To detect your GPU's SM version:
```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader   # e.g. 8.7 -> use 87
```

### Enable rerun visualizer for C++ code

1. Create virtual environment and install rerun SDK, with [uv](https://docs.astral.sh/uv/getting-started/installation/)
   providing a supported Python:
   ```bash
   uv venv --seed --python '>=3.12,<3.15' .venv
   source .venv/bin/activate
   uv pip install rerun-sdk==0.33.1
   ```
2. Specify virtual env with `CUVSLAM_TOOLS_PYENV` environment variable
   (defaults to `.venv` in repository root).
3. Update `build_release.sh` and set `USE_RERUN` to `ON`
4. Run any tool from tools folder

C++ unit tests disable Rerun by default, even in builds configured with `USE_RERUN=ON`. To enable the viewer for
interactive test debugging, ensure `rerun` is on `PATH` and set `RERUN=1`:

```bash
cd <build-dir>
RERUN=1 ctest --output-on-failure
```

# FAQ

**Q**: What Python versions are supported by PyCuVSLAM?

**A**: Pre-built wheels cover Python 3.10 (`cp310`), 3.11 (`cp311`) and 3.12 or later (`cp312-abi3`) on x86_64 with
Ubuntu 22.04 or newer, on Jetson Orin (`cu12`) and on Jetson Thor (`cu13`); see the
[wheel table](#install-from-wheels). When built from source, PyCuVSLAM supports Python 3.10 and later. The examples
and tools need Python 3.12 to 3.14; see the uv setup under [Install from Wheels](#install-from-wheels).


# Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

# Agent Skills

Customer-facing skills live under [skills/](skills/README.md), with `.agents/skills` and `.claude/skills` aliases
for local discovery. They cover cuVSLAM setup, troubleshooting, and dataset trajectory replay. The contributor-only
[CI/CD skill](.agents/contributor-skills/cuvslam-ci/SKILL.md) covers repository development workflows. See the skills
README for local discovery and installation.

# Feedback

Are you having problems running cuVSLAM or PyCuVSLAM? Do you have any suggestions? We'd love to hear your feedback in the [issues](https://github.com/nvidia-isaac/cuVSLAM/issues) tab.

# License

This project is licensed under the NVIDIA Community License, for details refer to the [LICENSE](LICENSE) file.
The third-party software included in the binary packages is listed in their `THIRD_PARTY_NOTICES.txt`, at the top
of the C++ package and in the `cuvslam` directory of the Python wheels; a build writes it to its build directory. The
third-party JavaScript, CSS and fonts in the documentation are listed in
[doc/THIRD_PARTY_NOTICES.txt](doc/THIRD_PARTY_NOTICES.txt), which also ships at the top of the documentation bundle.

# Citation

If you find this work useful in your research, please consider citing:
```bibtex
@article{korovko2025cuvslam,
      title={cuVSLAM: CUDA accelerated visual odometry and mapping},
      author={Alexander Korovko and Dmitry Slepichev and Alexander Efitorov and Aigul Dzhumamuratova and Viktor Kuznetsov and Hesam Rabeti and Joydeep Biswas and Soha Pouya},
      year={2025},
      eprint={2506.04359},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2506.04359},
}
```
