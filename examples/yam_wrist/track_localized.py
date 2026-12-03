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

"""Localizes the first frame of the top and wrist cameras in a saved (merged) SLAM map, then keeps tracking, shown in Rerun.

One tracker (odometry + SLAM) per arm runs in lockstep over the recording and all of them draw into the same Rerun
recording. For every arm, frame 0 goes through odometry and SLAM, then Slam.localize_in_map loads the map (guess =
ground truth pose of the rig in the map frame) and replaces that tracker's SLAM map with it; every following frame is
tracked, and the SLAM pose is in the map's frame. The map (landmarks, keyframes, pose graph) is drawn with
view_map.log_map next to the live cameras, their ground truth paths and SLAM paths; accuracy against the ground truth
is printed per arm (same frame, no alignment). Odometry uses the settings the arm's map was built with
(track_yam_maps.py): the gripper mask (none for the top camera) and the right arm's mask range.

Usage:
    python track_localized.py --data <recording> --map merged --merge-config merge.json [--arms top,left,right] [--save run.rrd]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation

import cuvslam

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from map_io import load_map  # noqa: E402
from track_yam_maps import default_mask_range  # noqa: E402
from track_yam_wrist import OdomSlamTracker, make_rig, masks_for_frame, pose_to_matrix, video_paths  # noqa: E402
from view_map import hidden_by_default, log_map, source_colors, table_grid  # noqa: E402

PATH_COLORS = {"top": [0, 255, 255], "left": [0, 0, 255], "right": [0, 255, 0]}  # SLAM paths
GT_COLORS = {"top": [0, 255, 255], "left": [255, 0, 0], "right": [255, 0, 0]}  # ground truth paths
OBSERVED_POINT_RADIUS = 0.002  # m; the 3D landmarks of the current observations are drawn as white points
SLAM_PATH_RADIUS, GT_PATH_RADIUS = 0.0013, 0.0005  # path line radii (m)


class Arm:
    """One wrist camera with its own tracker; poses are expressed in the merged map frame."""

    def __init__(self, name, args, calib, ts, obs_color):
        self.name, self.ts, self.obs_color = name, ts, obs_color
        entry = next(m for m in json.load(open(args.merge_config))["maps"] if m["path"].rstrip("/").endswith(name))
        align = json.load(open(os.path.join(entry["path"], "alignment.json")))
        R_align, table_h = np.array(align["R_world_from_cam0"]), align["table_height"]
        gt = np.array(json.load(open(os.path.join(entry["path"], "trajectory.json")))["ground_truth_world_from_left_camera"])
        self.gt_cam = np.array(entry["ref_from_map"]) @ gt  # ground truth camera poses in the merged map frame
        self.T_rig_cam = np.eye(4)
        self.T_rig_cam[:3, :3] = R_align
        self.caps = [cv2.VideoCapture(p) for p in video_paths(args.data, name)]
        self.n = min(len(ts), len(self.gt_cam), *(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in self.caps))
        w, h = calib["width"], calib["height"]
        mask = np.zeros((h, w), dtype=np.uint8)  # gripper mask of the wrist cameras, as when the map was built
        mask[int(round(h * 0.4)):, int(round(w * 0.5)):] = 255
        self.masks = None if name == "top" else [mask, mask.copy()]  # the fixed top camera has no gripper
        self.mask_range = default_mask_range(name)
        lo, hi = np.array([-1, -0.30, -1.0]), np.array([1, 0.01, 1.0])
        bounds = [cuvslam.Odometry.BoundingBox(min=(lo + [0, table_h, 0]).tolist(), max=(hi + [0, table_h, 0]).tolist())]
        odom_cfg = cuvslam.Odometry.Config(async_sba=False, rectified_stereo_camera=True, enable_observations_export=True,
                                           landmark_bounds=bounds, min_pnp_landmarks=19)
        self.tracker = OdomSlamTracker(make_rig(calib, R_align), odom_cfg,
                                       cuvslam.Slam.Config(sync_mode=True, map_cell_size=0.08))
        self.est, self.lost, self.path = {}, [], []
        K = np.array(calib["K"])
        rr.log(f"map/{name}/gt_trajectory", rr.LineStrips3D([self.gt_cam[:, :3, 3]], colors=[GT_COLORS[name]], radii=GT_PATH_RADIUS),
               static=True)
        rr.log(f"map/{name}/camera/left", rr.Pinhole(image_from_camera=K, width=w, height=h, image_plane_distance=0.05,
                                                     color=PATH_COLORS[name]), static=True)

    def read(self):
        out = []
        for c in self.caps:
            ok, bgr = c.read()
            out.append(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
        return out

    def start(self, args):
        """Track frame 0, then localize it in the map (guess = ground truth)."""
        frames = self.read()
        ts0 = int(round(self.ts[0] * 1e9))
        self.tracker.track(ts0, frames, masks=masks_for_frame(self.masks, self.mask_range, 0))
        true_rig = self.gt_cam[0] @ np.linalg.inv(self.T_rig_cam)
        guess = cuvslam.Pose(rotation=Rotation.from_matrix(true_rig[:3, :3]).as_quat().tolist(),
                             translation=true_rig[:3, 3].tolist())
        settings = cuvslam.Slam.LocalizationSettings(
            horizontal_search_radius=args.radius, vertical_search_radius=args.radius, horizontal_step=args.step,
            vertical_step=args.step, angular_step_rads=0.05)
        request = self.tracker.slam.localize_in_map(args.map, ts0, guess, frames, settings)
        request.wait(timeout=300)
        res = request.result()
        if res is None:
            sys.exit(f"[{self.name}] localization of frame 0 failed: {request.error_message}")
        T = pose_to_matrix(res.translation, res.rotation)
        print(f"[{self.name}] frame 0 localized: position error {np.linalg.norm(T[:3, 3] - true_rig[:3, 3]) * 100:.2f} cm, "
              f"rotation error {np.degrees(Rotation.from_matrix(T[:3, :3].T @ true_rig[:3, :3]).magnitude()):.2f} deg")

    def step(self, i, args):
        frames = self.read()
        odom, slam_pose = self.tracker.track(int(round(self.ts[i] * 1e9)), frames,
                                             masks=masks_for_frame(self.masks, self.mask_range, i))
        if odom.world_from_rig is None or slam_pose is None:
            self.lost.append(i)
            rr.log("events", rr.TextLog(f"[{self.name}] tracking lost at frame {i}", level=rr.TextLogLevel.WARN))
            rr.log(f"map/{self.name}/observed_landmarks", rr.Clear(recursive=False))
            return
        T_rig = pose_to_matrix(slam_pose.translation, slam_pose.rotation)  # rig in the map frame
        T_cam = T_rig @ self.T_rig_cam  # camera in the map frame
        self.est[i] = T_cam
        self.path.append(T_cam[:3, 3])
        rr.log(f"map/{self.name}/camera", rr.Transform3D(translation=T_cam[:3, 3], mat3x3=T_cam[:3, :3]))
        rr.log(f"map/{self.name}/slam_trajectory", rr.LineStrips3D([self.path], colors=[PATH_COLORS[self.name]],
                                                                    radii=SLAM_PATH_RADIUS))
        rr.log(f"map/{self.name}/gt_camera", rr.Transform3D(translation=self.gt_cam[i, :3, 3],
                                                             mat3x3=self.gt_cam[i, :3, :3]))
        if not args.no_images:
            rr.log(f"map/{self.name}/camera/left/image", rr.Image(frames[0]).compress(jpeg_quality=75))
        obs = self.tracker.odometry.get_last_observations(0)
        rr.log(f"map/{self.name}/camera/left/observations",
               rr.Points2D([[o.u, o.v] for o in obs], colors=[self.obs_color], radii=6))
        if self.name != "top":
            self.log_observed_landmarks(T_rig)

    def log_observed_landmarks(self, T_rig):
        """The 3D landmarks of the current 2D observations (same ids), in the map frame, as white points."""
        lms = self.tracker.odometry.get_last_landmarks()  # 3D points in the rig frame of this frame
        path = f"map/{self.name}/observed_landmarks"
        if not lms:
            rr.log(path, rr.Clear(recursive=False))
            return
        xyz = np.array([l.coords for l in lms])
        self.observed = (T_rig[:3, :3] @ xyz.T).T + T_rig[:3, 3]
        rr.log(path, rr.Points3D(self.observed, colors=[[255, 255, 255]], radii=OBSERVED_POINT_RADIUS))

    def report(self):
        idx = sorted(self.est)
        err = np.array([np.linalg.norm(self.est[i][:3, 3] - self.gt_cam[i, :3, 3]) for i in idx]) * 100
        rot = np.array([np.degrees(Rotation.from_matrix(self.est[i][:3, :3].T @ self.gt_cam[i, :3, :3]).magnitude())
                        for i in idx])
        return [f"[{self.name}] tracked {len(idx)}/{self.n - 1} frames after localization, {len(self.lost)} lost",
                f"[{self.name}] SLAM pose vs ground truth in the map frame (no alignment): position RMSE "
                f"{np.sqrt((err ** 2).mean()):.2f} cm, median {np.median(err):.2f}, max {err.max():.2f}; rotation median "
                f"{np.median(rot):.2f} deg, max {rot.max():.2f}",
                f"[{self.name}] final position error {err[-1]:.2f} cm; loop closures "
                f"{len(self.tracker.slam.get_loop_closure_poses())}"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--map", required=True, help="merged map folder")
    ap.add_argument("--merge-config", required=True, help="merge config: ref_from_map and the source map of each arm")
    ap.add_argument("--arms", default="top,left,right", help="comma-separated cameras: top, left, right")
    ap.add_argument("--map-extractor", default=None)
    ap.add_argument("--radius", type=float, default=0.2, help="localization search radius (m)")
    ap.add_argument("--step", type=float, default=0.05, help="localization search step (m)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--save", default=None, help="write .rrd instead of spawning the viewer")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()

    calib = json.load(open(os.path.join(args.data, "calibration.json")))
    ts = np.load(os.path.join(args.data, "timestamps.npy"))
    names = args.arms.split(",")

    venv_bin = os.path.dirname(sys.executable)
    if venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")
    info_path = os.path.join(args.map, "merge_info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else None
    rr.init("wrists_localized", spawn=args.save is None)
    if args.save:
        rr.save(args.save)
    rr.send_blueprint(rrb.Blueprint(
        rrb.Vertical(row_shares=[0.7, 0.3], contents=[
            rrb.Spatial3DView(origin="/", name="3D", contents=["+ /map/**"], overrides=hidden_by_default(info, args.map),
                              line_grid=table_grid(info, args.map)),
            rrb.Horizontal(contents=[rrb.Spatial2DView(origin=f"map/{a}/camera/left", name=f"{a} camera") for a in names]),
        ]), rrb.TimePanel(state="collapsed")))
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)
    log_map(load_map(args.map, args.map_extractor), info, args.map)  # the map is drawn once for all trackers

    colors = source_colors(info)  # observations in 2D use the colour of the camera's landmarks in 3D
    arms = [Arm(a, args, calib, ts, colors.get(a, [0, 255, 0])) for a in names]  # one tracker instance per arm
    n = min(a.n for a in arms)
    if args.max_frames:
        n = min(n, args.max_frames)
    for a in arms:
        a.start(args)
    for i in range(1, n):
        rr.set_time("frame", sequence=i)
        for a in arms:
            a.step(i, args)
        if i % 100 == 0:
            print(f"frame {i}/{n}", flush=True)
    lines = [line for a in arms for line in a.report()]
    print("\n".join(lines))
    rr.log("report", rr.TextDocument("\n".join(lines)), static=True)


if __name__ == "__main__":
    main()
