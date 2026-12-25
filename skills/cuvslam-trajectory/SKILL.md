---
name: cuvslam-trajectory
description: >-
  Replay recorded EuRoC/ASL, KITTI odometry, EDEX, or ROS bag data through NVIDIA
  cuVSLAM to export trajectory.txt, TUM poses, or KITTI poses. Also inspect replay
  inputs and validate existing TUM trajectory files. Use for a recorded-data pose
  deliverable; use cuvslam-onboard for first-time setup or live cameras, and
  cuvslam-troubleshoot for tracking failures or drift diagnosis.
license: NVIDIA Community License
allowed-tools: Read Glob Grep Bash Edit Write WebFetch
metadata:
  author: Zheng Wang <zhengwang@nvidia.com>
---

# cuVSLAM trajectory replay

Use the bundled scripts instead of writing a one-off tracker. They handle dataset detection, the extra-camera-frame
case, released/source API differences, atomic output, and validation.

`<skill-dir>` is this installed skill directory; `<cuvslam-repo>` is a separate cuVSLAM checkout
containing `VERSION` and `tools/python_tools/`. Do not assume the skill is installed inside that
checkout. Inspection and TUM validation use Python's standard library and need no CUDA runtime.
For validation-only requests, run step 4 directly; for inspection-only requests, stop after step 2.

## Defaults

Unless the user overrides them:

- output format: TUM, `timestamp tx ty tz qx qy qz qw`;
- filename: `trajectory.txt`;
- output directory: the supplied dataset directory, or the parent of a supplied dataset file;
- odometry mode: infer it from the data (`inertial` for EuRoC with IMU, `multicamera` for KITTI stereo, and from the
  rig/streams for EDEX).

Treat any user-specified format, filename, location, sequence, mode, calibration, or ROS topic mapping as
authoritative.

## Odometry or SLAM trajectory

Before replaying, ask whether the user needs the odometry or the SLAM trajectory, unless the request makes it clear
(full rule: "Odometry vs SLAM" in `<cuvslam-repo>/AGENTS.md`). This script cannot export a SLAM trajectory, and no
bundled tool writes one in TUM format: `cuvslam_tracker --use_slam true` (`<cuvslam-repo>/tools/python_tools`) writes
KITTI benchmark rows without timestamps, and frames without a SLAM pose get an odometry or copied pose there. For TUM,
run with `Tracker.Mode.OdometryWithSlamOffline`, `Odometry.Config(async_sba=False)`, and `Slam.Config(sync_mode=True)`,
so SLAM has finished when the last `track()` returns, then write each pose from `slam.get_all_slam_poses()` as
`timestamp tx ty tz qx qy qz qw`, with `timestamp_ns` converted to seconds.

## Replay command options

For TUM output named `trajectory.txt` in the default output directory, omit output flags entirely. When the user
requests an override, use these exact `replay_dataset.py` options:

| Option | Meaning |
| --- | --- |
| `--output PATH` | Output filename or full path. Relative paths resolve in the default output directory, not the shell's working directory. |
| `--output-format FORMAT` | Either `tum` (default) or `kitti`. |

With `--output-format kitti`, replay validates the output before publishing it: each row must contain 12 finite
values, and every replayed frame must have a pose. Empty, malformed, or incomplete output is rejected even if
`--min-coverage` is lower than 1; that option applies only to TUM output. A zero exit status and `"valid": true`
confirm successful KITTI validation.

`--output-path` and `--output-file` are unsupported. The `output_path` key printed by `--inspect` is a JSON field,
not a command-line option. Before adding an option not shown here, check its exact spelling and accepted values:

```bash
python3 <skill-dir>/scripts/replay_dataset.py --help
```

## Required workflow

1. Resolve the cuVSLAM repository and dataset paths. If the prompt does not identify one dataset and discovery finds
   multiple plausible inputs, ask which one to use. If the user wants a SLAM trajectory, produce it as
   [Odometry or SLAM trajectory](#odometry-or-slam-trajectory) describes, not with replay. Continue with replay only
   for an odometry trajectory; if the user wants both, give each its own output path.
2. Inspect without running:

   ```bash
   python3 <skill-dir>/scripts/replay_dataset.py <dataset> --repo <cuvslam-repo> --inspect
   ```

   Add `--sequence`, `--edex-config`, or `--dataset-format` when inspection reports ambiguity. Read
   [references/dataset-routing.md](references/dataset-routing.md) for format-specific flags, especially ROS bags.
3. Use a Python interpreter where both `cuvslam` and `cuvslam_tools` import. Prefer an existing compatible
   environment. Otherwise use the released-wheel bootstrap instead of starting a source build:

   ```bash
   python3 <skill-dir>/scripts/bootstrap_runtime.py --repo <cuvslam-repo>
   # Default: TUM trajectory.txt in the dataset directory, or beside a dataset file.
   <cuvslam-repo>/.venv-trajectory/bin/python \
       <skill-dir>/scripts/replay_dataset.py <dataset> --repo <cuvslam-repo>
   ```

   If the user requests a specific output location, pass it with `--output`:

   ```bash
   <cuvslam-repo>/.venv-trajectory/bin/python \
       <skill-dir>/scripts/replay_dataset.py <dataset> --repo <cuvslam-repo> \
       --output /requested/output/trajectory.txt --output-format tum
   ```

   The bootstrap selects the wheel by repository version, CUDA major, Python ABI, glibc, and architecture. It is
   safe to rerun after an interrupted install. If CUDA detection is ambiguous, inspect `/usr/local/cuda` and pass
   `--cuda-major 12|13`; do not select the driver-reported maximum CUDA version unless that runtime is installed. If
   no released wheel matches, explain the mismatch. Build from source only when necessary and compatible with the
   user's time/compute constraints; run it in the foreground and do not leave a polling wrapper as the deliverable.
4. The replay script validates both TUM and KITTI output automatically. For an existing or externally generated
   TUM file only, run:

   ```bash
   python3 <skill-dir>/scripts/validate_tum.py <trajectory-path> [--expected-rows N]
   ```

5. Report success only after the replay command, or for a SLAM trajectory the export, exits zero and validation
   prints `"valid": true`; validate a SLAM trajectory with `validate_tum.py` as in step 4. State the absolute
   output path, output format, pose source, poses written versus frames, tracking losses, and any deliberately
   excluded unmatched inputs.

## Invariants

- Do not claim that a background build or replay "will finish". Stay with the foreground command until it exits.
- Do not fabricate, copy, or substitute ground-truth poses for tracker output.
- Do not delete dataset rows, images, or calibration files to force synchronization. The replay script intersects
  EuRoC camera timestamps in memory and reports unmatched inputs.
- Do not silently invent ROS topics, a rig frame, or extrinsics. A ROS bag needs a matching extraction config.
- Do not launch Rerun for a trajectory-only request. The bundled path is headless.
- Preserve provider-native exit status and completion output when an evaluator may need execution provenance.
- If the user asks for KITTI output, pass `--output-format kitti`; otherwise keep the TUM default even for KITTI
  input.
