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
