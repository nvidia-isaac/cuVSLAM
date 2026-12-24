## Prerequisites

### Install PyCuVSLAM

The easiest way to get started is to install a pre-built wheel from the
[cuVSLAM releases page](https://github.com/nvidia-isaac/cuVSLAM/releases).
See the [root README](../README.md#install-from-wheels) for details.

Alternatively, you can [build cuVSLAM from source](../README.md#build-cuvslam) and
[install PyCuVSLAM from source](../README.md#install-from-source).

### Environment Setup (Optional)

#### Using Venv

The examples need Python 3.12 to 3.14, as declared in `pyproject.toml`. From this folder, [uv](https://docs.astral.sh/uv/getting-started/installation/) creates `.venv`
with such a Python, downloading one where the system has none (Ubuntu 22.04, Jetson Orin with JetPack 6), and installs
exactly the dependencies locked in `uv.lock`:

```bash
uv sync
source .venv/bin/activate
```

Then install the `cp312-abi3` PyCuVSLAM wheel with `uv pip install <wheel>`. A plain `uv sync` makes the environment
match `uv.lock` exactly, which removes the wheel; rerun it as `uv sync --inexact`.

#### Using Docker

See the [Docker README](../docker/README.md) for building and running PyCuVSLAM in a Docker container with RealSense camera support.

### Camera SDK Python wrappers

If you install an additional camera SDK Python wrapper, make sure it is compatible with the locked NumPy 2.x and does
not downgrade NumPy; `uv sync --inexact` restores the locked versions. For ZED examples, see
[ZED SDK Installation](zed/README.md#zed-sdk-installation).

## Examples and Guides

Explore various examples to quickly get started with cuVSLAM using [Python API (PyCuVSLAM)](#odometry-only-examples) or [C++ API](#c-api-examples).

> **Note:** All example scripts use the [Rerun viewer](https://rerun.io/docs/reference/viewer/overview) for interactive visualization of trajectories, camera frames, and mapped features. The Rerun UI will remain open after an example script finishes, allowing you to replay, inspect, and interact with the visualized session data.

### Odometry-Only Examples

- **Monocular Visual Odometry**
    - [EuRoC Dataset](euroc/README.md)

- **Monocular-Depth Visual Odometry**
    - [TUM Dataset](tum/README.md#running-monocular-depth-odometry)
    - [RealSense Live Camera](realsense/README.md#running-monocular-depth-visual-odometry)
    - [ZED Live Camera](zed/live/README.md#running-monocular-depth-visual-odometry)
    - [Orbbec Live Camera](orbbec/README.md#running-monocular-depth-visual-odometry)

- **Stereo Visual Odometry**
    - [KITTI Dataset](kitti/README.md#running-pycuvslam-stereo-visual-odometry)
    - [RealSense Live Camera](realsense/README.md#running-stereo-visual-odometry)
    - [ZED Live Camera](zed/live/README.md#running-stereo-visual-odometry)
    - [OAK-D Live Camera](oak-d/README.md#running-stereo-visual-odometry)
    - [Orbbec Live Camera](orbbec/README.md#running-stereo-visual-odometry)

- **Stereo Visual-Inertial Odometry**
    - [EuRoC Dataset](euroc/README.md#running-stereo-inertial-odometry)
    - [RealSense Live Camera](realsense/README.md#running-stereo-inertial-odometry)

- **Multi-Camera Stereo Visual Odometry**
    - [Tartan Ground Dataset](multicamera_edex/README.md#tartan-ground-dataset)
    - [R2B Galileo Dataset](multicamera_edex/README.md#r2b-galileo-dataset)
    - [RealSense Live Camera](realsense/README.md#running-multicamera-odometry)

- **Multisensor Odometry (cameras with and without depth, optional IMU)**
    - [Tartan Ground Dataset](multisensor/README.md)
    - [RealSense Live Camera](realsense/README.md#running-multisensor-odometry)
    - As an alternative mode in the [EuRoC](euroc/README.md#visual-tracking-modes) and
      [multi-camera](multicamera_edex/README.md) examples

### SLAM Examples

To add SLAM to an odometry-only example, switch its `Tracker` mode to the matching `OdometryWithSlam*` mode, pass a
`Slam.Config` whose `sync_mode` matches that mode
([required settings](../TROUBLESHOOTING.md#use-blocking-single-thread-execution-mode)), and read the SLAM pose from the
second value `tracker.track()` returns, as [kitti/track_kitti_slam.py](kitti/track_kitti_slam.py) does.

- [**Visual Mapping, Localization, and Map Saving/Loading**](kitti/README.md#slam-mapping-collecting-storing-loading-and-localization)
- [**Global Localization without a Guess Pose**](kitti/README.md#global-localization-without-a-guess-pose)
- [**Visual Global Localization on the CODa Dataset**](vpr/coda/README.md)
- [**Visual Global Localization on a RealSense Camera**](vpr/realsense/README.md)
- [**Large-Scale Maps: Map in Memory vs Connected Mode**](large_scale_map/README.md)

### Advanced Features and Guides

- **Distorted Images**
    - [EuRoC Dataset](euroc/README.md#distortion-models)
    - [OAK-D Live Camera](oak-d/README.md#running-stereo-visual-odometry)
    - [ZED Live Camera](zed/live/README.md#using-distorted-images)

- **Image Masking**
    - [Static Masks](tum/README.md#masking-regions-to-prevent-feature-selection)
    - [Dynamic Masks](kitti/README.md#dynamic-masks-with-pytorch-tensors)

- [**PyTorch GPU Tensor Handling**](kitti/README.md#example-real-time-car-segmentation)

- [**ZED Camera live recording and offline tracking SVO2**](zed/recording/README.md)

- [**RealSense Multi-Camera Assembly Guide**](realsense/multicamera_hardware_assembly.md)

- [**Nvblox live 3D reconstruction**](https://nvidia-isaac.github.io/nvblox/v0.0.9/pages/torch_examples_realsense.html#realsense-live-example)

### C++ API Examples

- [**EuRoC VIO and SLAM (C++)**](euroc/cpp/README.md)
