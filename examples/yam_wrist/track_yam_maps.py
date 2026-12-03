#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA software released under the NVIDIA Community License is intended to be used to enable
# the further development of AI and robotics technologies. Such software has been designed, tested,
# and optimized for use with NVIDIA hardware, and this License grants permission to use the software
# solely with such hardware.
# Subject to the terms of this License, NVIDIA confirms that you are free to commercially use,
# modify, and distribute the software with NVIDIA hardware. NVIDIA does not claim ownership of any
# outputs generated using the software or derivative works thereof. Any code contributions that you
# share with NVIDIA are licensed to NVIDIA as feedback under this License and may be incorporated
# in future releases without notice or attribution.
# By using, reproducing, modifying, distributing, performing, or displaying any portion or element
# of the software or derivative works thereof, you agree to be bound by this License.

"""Headless cuVSLAM mapping of the YAM left wrist, top and right wrist stereo cameras (no Rerun).

Each camera is tracked independently with odometry + SLAM using the same settings as track_yam_wrist.py, and its SLAM
map is written through the API (Slam.save_map -> LMDB database) to <out>/<arm>/. Each map also gets alignment.json
(table alignment of the map's own world frame) and trajectory.json (per-frame world_from_left_camera of the odometry
and of the final SLAM poses, in the map's frame, plus ground truth in the same frame when available).

Usage:
    python track_yam_maps.py --data yam_flat_boxes_stereo/recording --out maps [--arms left,top,right]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

import cuvslam

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from track_yam_wrist import (OdomSlamTracker, evaluate, fit_table_plane, load_ground_truth,  # noqa: E402
                             make_rig, masks_for_frame, pose_to_matrix, table_aligned_rotation, video_paths)


def default_mask_range(arm):
    return (57, 302) if arm == "right" else None


def track_arm(data_dir, out_dir, arm, calib, timestamps_s, args):
    w, h = calib["width"], calib["height"]
    caps = [cv2.VideoCapture(p) for p in video_paths(data_dir, arm)]
    if not all(c.isOpened() for c in caps):
        raise RuntimeError(f"failed to open videos of {arm}")
    n = min(len(timestamps_s), *(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps))
    if args.max_frames:
        n = min(n, args.max_frames)

    masks = None
    if arm != "top":  # gripper mask, same defaults as track_yam_wrist.py
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[int(round(h * 0.4)):, int(round(w * 0.5)):] = 255
        masks = [mask, mask.copy()]
    mask_range = default_mask_range(arm)

    normal, height, inliers, total = fit_table_plane(data_dir, calib, masks, timestamps_s, args.plane_frames, arm=arm,
                                                     mask_range=mask_range)
    R_align = table_aligned_rotation(normal)
    print(f"[{arm}] table plane: {len(inliers)}/{total} landmarks, camera height {height:.4f} m")
    T_rig_cam = np.eye(4)
    T_rig_cam[:3, :3] = R_align

    lo, hi = np.array([-1, -0.30, -1.0]), np.array([1, 0.01, 1.0])  # table-frame workspace, as in track_yam_wrist.py
    bounds = [cuvslam.Odometry.BoundingBox(min=(lo + [0, height, 0]).tolist(), max=(hi + [0, height, 0]).tolist())]
    odom_cfg = cuvslam.Odometry.Config(async_sba=False, rectified_stereo_camera=True, landmark_bounds=bounds,
                                       min_pnp_landmarks=19)
    slam_cfg = cuvslam.Slam.Config(sync_mode=True, map_cell_size=args.cell_size)
    tracker = OdomSlamTracker(make_rig(calib, R_align), odom_cfg, slam_cfg)

    gt = load_ground_truth(data_dir, n, arm)
    if gt is not None:
        gt = T_rig_cam @ gt  # first-camera frame -> this map's world frame

    est_frames, est_poses, failed = [], [], []
    for i in range(n):
        frames = []
        for cap in caps:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
        if len(frames) != 2:
            break
        est, _ = tracker.track(int(round(timestamps_s[i] * 1e9)), frames, masks=masks_for_frame(masks, mask_range, i))
        if est.world_from_rig is None:
            failed.append(i)
            continue
        p = est.world_from_rig.pose
        est_frames.append(i)
        est_poses.append(pose_to_matrix(p.translation, p.rotation) @ T_rig_cam)

    frame_by_ts = {int(round(t * 1e9)): i for i, t in enumerate(timestamps_s[:n])}
    s_frames, s_poses = [], []
    for ps in tracker.slam.get_all_slam_poses():
        i = frame_by_ts.get(ps.timestamp_ns)
        if i is not None:
            s_frames.append(i)
            s_poses.append(pose_to_matrix(ps.pose.translation, ps.pose.rotation) @ T_rig_cam)
    print(f"[{arm}] tracked {len(est_frames)}/{n} frames ({len(failed)} lost), {len(s_frames)} SLAM poses, "
          f"{len(tracker.slam.get_loop_closure_poses())} loop closures")
    if gt is not None:
        for line in evaluate("odometry", est_frames, est_poses, gt) + evaluate("SLAM", s_frames, s_poses, gt):
            print(f"[{arm}] {line}")

    map_dir = os.path.join(out_dir, arm)
    os.makedirs(map_dir, exist_ok=True)
    saved = tracker.slam.save_map(map_dir)  # writes the LMDB database (data.mdb) into map_dir
    ok = saved.wait(timeout=120) and saved.result()
    if not ok:
        raise RuntimeError(f"failed to save the map of {arm} to {map_dir}")
    with open(os.path.join(map_dir, "alignment.json"), "w") as f:
        json.dump({"arm": arm, "R_world_from_cam0": R_align.tolist(), "table_height": float(height),
                   "cell_size": args.cell_size, "frames": n}, f, indent=2)
    with open(os.path.join(map_dir, "trajectory.json"), "w") as f:
        json.dump({
            "odometry": {"frames": est_frames, "world_from_left_camera": [p.tolist() for p in est_poses]},
            "slam": {"frames": s_frames, "world_from_left_camera": [p.tolist() for p in s_poses]},
            "ground_truth_world_from_left_camera": None if gt is None else gt.tolist(),
        }, f)
    print(f"[{arm}] map saved to {map_dir}")
    # Free the SLAM session (releases the GPU) before the next arm.
    del tracker


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="yam_flat_boxes_stereo/recording")
    ap.add_argument("--out", default="maps", help="output folder; one LMDB map per camera in <out>/<arm>/")
    ap.add_argument("--arms", default="left,top,right", help="comma-separated subset of left,top,right")
    ap.add_argument("--cell-size", type=float, default=0.08, help="SLAM landmark spatial index cell size in metres")
    ap.add_argument("--plane-frames", type=int, default=30, help="frames used to fit the table plane")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    with open(os.path.join(args.data, "calibration.json")) as f:
        calib = json.load(f)
    timestamps_s = np.load(os.path.join(args.data, "timestamps.npy"))
    for arm in args.arms.split(","):
        track_arm(args.data, args.out, arm, calib, timestamps_s, args)


if __name__ == "__main__":
    main()
