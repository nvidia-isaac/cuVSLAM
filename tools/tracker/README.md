Obsolete. Read [tools/ROADMAP.md](../ROADMAP.md).

cuVSLAM tracker
==============

This is the standalone command line application for image sequence tracking.
Tracker use edex files as input and output. Edex files (cuVSLAM Data EXchange) is
the json-based scene description format. Edex could store image sequences,
camera extrincis, 2d tracks, 3d tracking results (camera curves and 3d tracks positions).


Command Line
------------
Usage:

```shell
tracker --edex FOLDER [--edex_filename stereo.edex] [options] [--set KEY=VALUE]... [--profile FILE]...
```

FOLDER is relative to the CUVSLAM_DATASETS environment variable unless `--use_seq_path=false`. `--help` lists the
tool's options, such as `--output_poses`, `--use_slam` and `--sba_mode`. The odometry and SLAM parameters come from
`--set` and `--profile`; `--help-params` lists them. For example:

```shell
tracker --edex euroc/MH_01_easy --set odometry.odometry_mode=inertial --use_slam --set slam.max_pose_graph_nodes=500
```

Unlike the public API, this tool defaults to `odometry.sof.multicam_mode=moderate`, `odometry.sba.async=false` and
`slam.reproduce_mode=true`.
