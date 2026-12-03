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

"""Localizes every frame of the left (or right) wrist camera in a saved (merged) SLAM map and reports statistics.

Each frame is localized independently with Slam.localize_in_map (the map is loaded from disk for every call). The map
has no place recognition, so every call needs a pose guess: the ground-truth rig pose in the map frame, optionally
shifted by a random offset (--guess-xyz-cm, --guess-deg; default 0 = exact ground truth). The result is compared with
the ground truth; per-frame results go to a CSV.

Usage:
    python localize_in_map_frames.py --data <recording> --map merged --merge-config merge.json --arm left --out loc.csv
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import cuvslam

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from track_yam_wrist import make_rig, video_paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--map", required=True, help="merged map folder")
    ap.add_argument("--merge-config", required=True, help="merge config: ref_from_map and source map of the arm")
    ap.add_argument("--arm", default="left", choices=["left", "right", "top"])
    ap.add_argument("--out", default="localization.csv")
    ap.add_argument("--guess-xyz-cm", type=float, default=0.0, help="guess position offset (norm, random direction)")
    ap.add_argument("--guess-deg", type=float, default=0.0, help="guess rotation offset (random axis)")
    ap.add_argument("--radius", type=float, default=0.2, help="horizontal and vertical search radius (m)")
    ap.add_argument("--step", type=float, default=0.05, help="search step (m)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ok-cm", type=float, default=2.0, help="a localization within this position error is accurate")
    args = ap.parse_args()

    calib = json.load(open(os.path.join(args.data, "calibration.json")))
    ts = np.load(os.path.join(args.data, "timestamps.npy"))
    entry = next(m for m in json.load(open(args.merge_config))["maps"] if m["path"].rstrip("/").endswith(args.arm))
    T_ref = np.array(entry["ref_from_map"])
    R_align = np.array(json.load(open(os.path.join(entry["path"], "alignment.json")))["R_world_from_cam0"])
    gt_cam = np.array(json.load(open(os.path.join(entry["path"], "trajectory.json")))["ground_truth_world_from_left_camera"])
    T_rig_cam = np.eye(4)
    T_rig_cam[:3, :3] = R_align

    rig = make_rig(calib, R_align)
    odom = cuvslam.Odometry(rig, cuvslam.Odometry.Config(rectified_stereo_camera=True))
    slam = cuvslam.Slam(rig, odom.get_primary_cameras(), cuvslam.Slam.Config(sync_mode=True, map_cell_size=0.08))
    settings = cuvslam.Slam.LocalizationSettings(horizontal_search_radius=args.radius, vertical_search_radius=args.radius,
                                                 horizontal_step=args.step, vertical_step=args.step,
                                                 angular_step_rads=0.05)
    caps = [cv2.VideoCapture(p) for p in video_paths(args.data, args.arm)]
    n = min(len(ts), len(gt_cam), *(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps))
    if args.max_frames:
        n = min(n, args.max_frames)
    rng = np.random.default_rng(args.seed)

    rows = []
    t_start = time.time()
    for i in range(n):
        imgs = []
        for c in caps:
            ok, bgr = c.read()
            imgs.append(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
        true_rig = T_ref @ gt_cam[i] @ np.linalg.inv(T_rig_cam)  # rig pose in the merged map frame
        guess = true_rig.copy()
        if args.guess_xyz_cm > 0 or args.guess_deg > 0:
            d = rng.normal(size=3)
            axis = rng.normal(size=3)
            guess[:3, 3] += d / np.linalg.norm(d) * args.guess_xyz_cm / 100.0
            guess[:3, :3] = Rotation.from_rotvec(
                axis / np.linalg.norm(axis) * np.radians(args.guess_deg)).as_matrix() @ guess[:3, :3]
        t0 = time.time()
        req = slam.localize_in_map(args.map, int(round(ts[i] * 1e9)),
                                   cuvslam.Pose(rotation=Rotation.from_matrix(guess[:3, :3]).as_quat().tolist(),
                                                translation=guess[:3, 3].tolist()), imgs, settings)
        req.wait(timeout=300)
        res = req.result()
        row = {"frame": i, "success": res is not None, "seconds": round(time.time() - t0, 3),
               "guess_err_cm": round(float(np.linalg.norm(guess[:3, 3] - true_rig[:3, 3])) * 100, 3),
               "pos_err_cm": "", "rot_err_deg": ""}
        if res is not None:
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(res.rotation).as_matrix()
            T[:3, 3] = res.translation
            row["pos_err_cm"] = round(float(np.linalg.norm(T[:3, 3] - true_rig[:3, 3])) * 100, 3)
            row["rot_err_deg"] = round(float(np.degrees(Rotation.from_matrix(T[:3, :3].T @ true_rig[:3, :3]).magnitude())), 3)
        rows.append(row)
        if i % 50 == 0:
            print(f"frame {i}/{n}: {'ok' if row['success'] else 'FAILED'} pos err {row['pos_err_cm']} cm "
                  f"({time.time() - t_start:.0f} s)", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r["success"]]
    pos = np.array([r["pos_err_cm"] for r in ok], dtype=float)
    rot = np.array([r["rot_err_deg"] for r in ok], dtype=float)
    acc = pos <= args.ok_cm
    print(f"\n{args.arm} wrist frames localized in {args.map}: {len(ok)}/{n} succeeded ({100 * len(ok) / n:.1f}%), "
          f"{int(acc.sum())}/{n} accurate (<= {args.ok_cm:g} cm, {100 * acc.sum() / n:.1f}%)")
    if len(ok):
        print(f"position error cm: median {np.median(pos):.2f}, mean {pos.mean():.2f}, p95 {np.percentile(pos, 95):.2f}, "
              f"max {pos.max():.2f}; rotation error deg: median {np.median(rot):.2f}, p95 {np.percentile(rot, 95):.2f}, "
              f"max {rot.max():.2f}")
    print("success rate per 100 frames: " + ", ".join(
        f"{a}-{min(a + 99, n - 1)}: {100 * sum(r['success'] for r in rows[a:a + 100]) / len(rows[a:a + 100]):.0f}%"
        for a in range(0, n, 100)))
    print(f"mean localization time {np.mean([r['seconds'] for r in rows]):.2f} s; per-frame results in {args.out}")


if __name__ == "__main__":
    main()
