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

"""cuVSLAM stereo tracking of a YAM manipulator wrist camera with Rerun visualization.

Stereo pair: <data>/<arm>_wrist_left_camera.mp4 + <data>/<arm>_wrist_right_camera.mp4 (rectified, zero distortion),
arm = left (default) or right. Ground truth (left eye) from <data>/left_eye_poses.npz is overlaid for comparison.
See README.md in this folder for the pipeline and the tuned settings.

Usage:
    python track_yam_wrist.py --data yam_flat_boxes_stereo/recording [--arm right] [--save run.rrd]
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

def gt_camera_name(arm):
    return f"{camera_prefix(arm)}_left_camera"  # ground truth is given for the left eye of each stereo pair


def camera_prefix(arm):
    """File-name prefix of a stereo pair: left/right wrist cameras, or the fixed top camera."""
    return "top" if arm == "top" else f"{arm}_wrist"


def video_paths(data_dir, arm):
    return [os.path.join(data_dir, f"{camera_prefix(arm)}_{side}_camera.mp4") for side in ("left", "right")]


def color_from_id(identifier):
    return [(identifier * 17) % 256, (identifier * 31) % 256, (identifier * 47) % 256]


def pose_to_matrix(translation, quat_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = translation
    return T


def umeyama(src, dst, with_scale):
    """Find s, R, t minimizing ||dst - (s R src + t)||. src, dst: (N, 3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum() if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def evaluate(name, frames, poses, gt):
    if len(frames) < 3:
        return [f"[{name}] too few poses to evaluate"]
    p_est = np.array(poses)[:, :3, 3]
    p_gt = gt[frames, :3, 3]
    gt_len = np.sum(np.linalg.norm(np.diff(p_gt, axis=0), axis=1))
    est_len = np.sum(np.linalg.norm(np.diff(p_est, axis=0), axis=1))
    _, R, t = umeyama(p_est, p_gt, with_scale=False)
    s, Rs, ts = umeyama(p_est, p_gt, with_scale=True)
    final_err = np.linalg.norm(p_est[-1] - p_gt[-1])
    if gt_len < 1e-3:
        # Static camera (e.g. the fixed top camera): path-relative numbers and trajectory alignment are undefined.
        R_final = np.array(poses)[-1, :3, :3].T @ gt[frames[-1], :3, :3]
        max_dev = np.max(np.linalg.norm(p_est - p_gt, axis=1))
        return [
            f"[{name}] static camera (gt path {gt_len * 1000:.2f} mm); estimated path {est_len * 100:.2f} cm",
            f"[{name}] ATE RMSE raw:    {rmse(p_est, p_gt) * 100:.2f} cm, max position error {max_dev * 100:.2f} cm",
            f"[{name}] final error: {final_err * 100:.2f} cm, "
            f"{np.degrees(Rotation.from_matrix(R_final).magnitude()):.3f} deg",
        ]
    return [
        f"[{name}] path length: est {est_len:.3f} m, gt {gt_len:.3f} m (ratio {est_len / gt_len:.3f})",
        f"[{name}] ATE RMSE raw:    {rmse(p_est, p_gt) * 100:.2f} cm",
        f"[{name}] ATE RMSE SE(3):  {rmse((R @ p_est.T).T + t, p_gt) * 100:.2f} cm",
        f"[{name}] ATE RMSE Sim(3): {rmse(s * (Rs @ p_est.T).T + ts, p_gt) * 100:.2f} cm (scale {s:.4f})",
        f"[{name}] final position error: {final_err * 100:.2f} cm ({final_err / gt_len * 100:.2f}% of path)",
    ]


LSI_QUERY_BIAS = 3  # LSIGrid::QueryLandmarksByCameraPoseV, FetchStrategy::Volume: +-3 cells per axis
AXIS_DIRS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)


def voxel_of(p, cell):
    # lsi_grid_cell_id.h CellIdFromXYZ: floor(eye / cell_size) per axis
    return tuple(np.floor(np.asarray(p) / cell).astype(int))


def voxel_center(v, cell):
    return (np.asarray(v, dtype=float) + 0.5) * cell


def dominant_plane(direction):
    # lsi_grid_cell_id.h: plane = axis of max |component|, +3 when that component is negative
    k = int(np.argmax(np.abs(direction)))
    return k + 3 if direction[k] < 0 else k


class LsiGridLogger:
    """Rebuilds the SLAM landmark spatial index (LSI) layout from what the Python API exposes.

    Exact: voxel index of every keyframe eye (camera centre), the current voxel, and the loop-closure query volume.
    Approximate: per-voxel view-direction planes use the keyframe optical axis instead of each eye->landmark ray.
    """

    def __init__(self, tracker, cell, eyes_in_rig, fwd_in_rig=(0.0, 0.0, 1.0)):
        self.slam = tracker.slam
        self.cell = cell
        self.eyes_in_rig = eyes_in_rig
        self.fwd_in_rig = np.asarray(fwd_in_rig, dtype=float)  # left camera optical axis in the rig frame
        self.lc_count = 0
        # The Python getters enable the data layers on first call; data shows up from later frames on.
        self.slam.get_pose_graph()
        self.slam.get_landmarks(cuvslam.Slam.DataLayer.Map)
        self.slam.get_landmarks(cuvslam.Slam.DataLayer.LoopClosure)

    def log_query_volume(self, T_world_rig):
        cell = self.cell
        v = voxel_of(T_world_rig[:3, 3], cell)
        rr.log("world/lsi/current_cell", rr.Boxes3D(
            centers=[voxel_center(v, cell)], half_sizes=[[cell / 2] * 3], colors=[[255, 60, 60]],
            fill_mode=rr.components.FillMode.TransparentFillMajorWireframe, radii=0.0015))
        n = 2 * LSI_QUERY_BIAS + 1
        rr.log("world/lsi/query_volume", rr.Boxes3D(
            centers=[voxel_center(v, cell)], half_sizes=[[n * cell / 2] * 3], colors=[[255, 200, 0]],
            fill_mode=rr.components.FillMode.MajorWireframe, radii=0.001))

    def log_map(self):
        cell = self.cell
        graph = self.slam.get_pose_graph()
        voxels = {}
        kf_pos = []
        for node in graph.nodes:
            T = pose_to_matrix(node.node_pose.translation, node.node_pose.rotation)
            fwd = T[:3, :3] @ self.fwd_in_rig
            for eye in self.eyes_in_rig:
                p = T[:3, :3] @ eye + T[:3, 3]
                entry = voxels.setdefault(voxel_of(p, cell), {"kf": set(), "planes": set()})
                entry["kf"].add(node.id)
                entry["planes"].add(dominant_plane(fwd))
            kf_pos.append(T[:3, 3])
        if voxels:
            keys = list(voxels)
            counts = np.array([len(voxels[k]["kf"]) for k in keys])
            t = counts / counts.max()
            colors = np.stack([60 + 100 * t, 120 + 100 * t, 255 - 60 * t, np.full_like(t, 70)], 1).astype(np.uint8)
            rr.log("world/lsi/occupied_cells", rr.Boxes3D(
                centers=[voxel_center(k, cell) for k in keys], half_sizes=[[cell / 2] * 3] * len(keys),
                colors=colors, labels=[f"{c} kf" for c in counts], show_labels=False,
                fill_mode=rr.components.FillMode.TransparentFillMajorWireframe, radii=0.001))
            origins, vectors = [], []
            for k in keys:
                for plane in voxels[k]["planes"]:
                    origins.append(voxel_center(k, cell))
                    vectors.append(AXIS_DIRS[plane] * cell * 0.45)
            rr.log("world/lsi/cell_view_planes_approx", rr.Arrows3D(
                origins=origins, vectors=vectors, colors=[[200, 120, 255]], radii=0.001))
        if kf_pos:
            rr.log("world/lsi/keyframes", rr.Points3D(kf_pos, colors=[[255, 255, 255]], radii=0.003))
        lms = self.slam.get_landmarks(cuvslam.Slam.DataLayer.Map).landmarks
        if lms:
            rr.log("world/lsi/map_landmarks", rr.Points3D([l.coords for l in lms], colors=[[150, 150, 150]],
                                                          radii=0.0015))
        return len(voxels), len(graph.nodes), len(lms)

    def check_loop_closure(self, frame):
        n = len(self.slam.get_loop_closure_poses())
        if n <= self.lc_count:
            # LC landmarks belong only to the frame where the loop closure happened
            rr.log("world/lsi/loop_closure_landmarks", rr.Clear(recursive=False))
            return False
        self.lc_count = n
        lc = self.slam.get_landmarks(cuvslam.Slam.DataLayer.LoopClosure).landmarks
        if lc:
            rr.log("world/lsi/loop_closure_landmarks", rr.Points3D([l.coords for l in lc], colors=[[255, 0, 255]],
                                                                   radii=0.004))
        msg = f"loop closure #{n} at frame {frame} ({len(lc)} landmarks)"
        rr.log("events", rr.TextLog(msg, level=rr.TextLogLevel.INFO))
        print(msg)
        return True


class OdomSlamTracker:
    """Python equivalent of cuvslam.Tracker (libs/cuvslam/tracker.cpp) that can pass per-frame Odometry.Internals.

    Needed for blur: Odometry::Track rebuilds per-frame settings from Internals{} (box3_prefilter=false) on every
    call, which overrides Odometry.Config.use_denoising, and Tracker.track() has no way to pass internals.
    """

    def __init__(self, rig, odom_cfg, slam_cfg=None, blur=False):
        self.odometry = cuvslam.Odometry(rig, odom_cfg)
        self.slam = cuvslam.Slam(rig, self.odometry.get_primary_cameras(), slam_cfg) if slam_cfg else None
        self.internals = None
        if blur:
            self.internals = cuvslam.Odometry.Internals()
            self.internals.box3_prefilter = True

    def track(self, timestamp_ns, images, masks=None):
        est = self.odometry.track(timestamp_ns, images, masks=masks, internals=self.internals)
        slam_pose = None
        # Same as Tracker::Track: SLAM only advances on frames where odometry produced a pose.
        if self.slam is not None and est.world_from_rig is not None:
            self.slam.track(self.odometry.get_state())
            slam_pose = self.slam.get_pose()
        return est, slam_pose


def make_rig(calib, R_rig_from_cam=None):
    """Stereo rig. The rig origin is always the left camera centre.

    R_rig_from_cam (3x3) rotates both cameras inside the rig (same rotation keeps them rectified). Since odometry
    starts at world_from_rig = identity, this rotation is effectively the initial camera orientation in the world.
    """
    R = np.eye(3) if R_rig_from_cam is None else np.asarray(R_rig_from_cam, dtype=float)
    q = Rotation.from_matrix(R).as_quat().tolist()
    w, h = calib["width"], calib["height"]
    cameras = [cuvslam.Camera(), cuvslam.Camera()]
    for cam in cameras:
        cam.size = (w, h)
        cam.focal = (calib["fx"], calib["fy"])
        cam.principal = (calib["cx"], calib["cy"])
        cam.distortion = cuvslam.Distortion(cuvslam.Distortion.Model.Pinhole)
    cameras[0].rig_from_camera = cuvslam.Pose(rotation=q, translation=[0.0, 0.0, 0.0])
    # Right eye sits at +baseline along the left camera's X.
    cameras[1].rig_from_camera = cuvslam.Pose(
        rotation=q, translation=(R @ np.array(calib["right_eye_in_left_optical_m"])).tolist()
    )
    return cuvslam.Rig(cameras)


def masks_for_frame(masks, mask_range, i):
    """The image masks for frame i: only inside the inclusive [start, end] range when one is given."""
    if masks is None or (mask_range is not None and not mask_range[0] <= i <= mask_range[1]):
        return None
    return masks


def fit_table_plane(data_dir, calib, masks, timestamps_s, n_frames, arm="left", inlier_m=0.01, iters=3000, seed=0,
                    mask_range=None):
    """Pass 1: odometry over the first n_frames, then RANSAC the plane supported by the most landmarks.

    Returns (normal, height, inlier_points, total_points) in the first left-camera frame; the normal points from the
    plane towards the camera, height = camera distance to the plane.
    """
    caps = [cv2.VideoCapture(p) for p in video_paths(data_dir, arm)]
    odom = cuvslam.Odometry(make_rig(calib), cuvslam.Odometry.Config(
        async_sba=False, rectified_stereo_camera=True, enable_final_landmarks_export=True))
    for i in range(n_frames):
        frames = [np.ascontiguousarray(cv2.cvtColor(c.read()[1], cv2.COLOR_BGR2GRAY)) for c in caps]
        odom.track(int(round(timestamps_s[i] * 1e9)), frames, masks=masks_for_frame(masks, mask_range, i))
    P = np.array(list(odom.get_final_landmarks().values()), dtype=float)
    if len(P) < 3:
        raise RuntimeError("not enough landmarks to fit the table plane")
    rng = np.random.default_rng(seed)
    best_count, best_inl = 0, None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        length = np.linalg.norm(nrm)
        if length < 1e-9:
            continue
        nrm /= length
        inl = np.abs(P @ nrm - nrm @ a) < inlier_m
        if inl.sum() > best_count:
            best_count, best_inl = inl.sum(), inl
    Q = P[best_inl]
    centroid = Q.mean(0)
    nrm = np.linalg.svd(Q - centroid)[2][-1]  # least-squares refit on the inliers
    d = -nrm @ centroid
    if d < 0:  # camera (origin) must be on the positive side
        nrm, d = -nrm, -d
    return nrm, d, Q, len(P)


def table_aligned_rotation(normal_up):
    """Rotation (rows = new axes in camera coords) of a frame with Y pointing down into the table (cuVSLAM Y-down),
    X = camera X projected onto the table plane, Z = X x Y."""
    y = -normal_up / np.linalg.norm(normal_up)
    x = np.array([1.0, 0.0, 0.0]) - y[0] * y
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z])  # R_world_from_cam0


def setup_rerun(args, K, w, h):
    # spawn=True looks up the `rerun` viewer on PATH; make the venv's one findable when the venv isn't activated.
    venv_bin = os.path.dirname(sys.executable)
    if venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")
    rr.init(f"{camera_prefix(args.arm)}_cuvslam", spawn=args.save is None)
    if args.save:
        rr.save(args.save)
    rr.send_blueprint(rrb.Blueprint(
        rrb.Vertical(
            row_shares=[0.6, 0.4],
            contents=[
                rrb.Spatial3DView(origin="/", name="3D", contents=["+ /world/**", "+ /table_frame/**"]),
                rrb.Horizontal(contents=[
                    rrb.Spatial2DView(origin="world/cam_odom/left", name="left + features"),
                    rrb.Spatial2DView(origin="right_image", name="right"),
                ]),
            ],
        ),
        rrb.TimePanel(state="collapsed"),
    ))
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)
    rr.log("world/origin", rr.Arrows3D(  # cuVSLAM world origin = left camera at frame 0
        vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    ), static=True)
    # Odometry camera (orange, carries the image + features) and SLAM camera (blue, frustum only).
    rr.log("world/cam_odom/left", rr.Pinhole(image_from_camera=K, width=w, height=h, image_plane_distance=0.05,
                                             color=[255, 80, 0]), static=True)
    rr.log("world/cam_slam/left", rr.Pinhole(image_from_camera=K, width=w, height=h, image_plane_distance=0.05,
                                             color=[0, 120, 255]), static=True)


def load_ground_truth(data_dir, n, arm="left"):
    path = os.path.join(data_dir, "left_eye_poses.npz")
    if not os.path.exists(path):
        return None
    gt = np.load(path)
    names = [str(x) for x in gt["camera_names"]]
    if gt_camera_name(arm) not in names:
        return None
    T = gt["T_world_from_camera"][:n, names.index(gt_camera_name(arm))]
    # Express in the first left-camera frame == cuVSLAM odometry world frame.
    return np.linalg.inv(T[0]) @ T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="yam_flat_boxes_stereo/recording")
    ap.add_argument("--rgb", action="store_true", help="feed RGB instead of grayscale")
    ap.add_argument("--blur", action="store_true",
                    help="3x3 box blur on the image pyramid before tracking (box3_prefilter, passed per frame "
                         "because Odometry.Config.use_denoising is overridden per frame in this build)")
    ap.add_argument("--slam", action=argparse.BooleanOptionalAction, default=True,
                    help="SLAM with loop closure, synchronous (blocking) offline mode; --no-slam for odometry only")
    ap.add_argument("--cell-size", type=float, default=0.08,
                    help="SLAM LSI grid cell size in metres (0 = auto: 4 x baseline = 0.2 m)")
    ap.add_argument("--lsi-every", type=int, default=1,
                    help="refresh LSI grid / map landmarks every N frames (1 = per-frame state)")
    ap.add_argument("--mask-br", type=float, default=None,
                    help="mask the bottom-right corner: fraction of image width excluded (0 = no mask). "
                         "Default: 0.5 for the wrist cameras, 0 (no mask) for the top camera")
    ap.add_argument("--mask-frames", metavar="START,END", default=None,
                    help="apply the mask only on frames START..END (inclusive), or 'all'. Default: left arm all frames, "
                         "right arm 57,302 (tuned for lowest ATE on this recording)")
    ap.add_argument("--mask-br-h", type=float, default=0.6,
                    help="fraction of image height excluded by the bottom-right mask (default 0.6: y >= 40%%)")
    ap.add_argument("--align-table", action=argparse.BooleanOptionalAction, default=True,
                    help="fit the table plane and start cuVSLAM in a table-aligned world (Y down = table normal)")
    ap.add_argument("--plane-frames", type=int, default=30, help="frames used to fit the table plane")
    ap.add_argument("--bounds", action="append", metavar="XMIN,YMIN,ZMIN,XMAX,YMAX,ZMAX",
                    help="scene box in the table frame (table at y=0, Y down) where new landmarks are kept; "
                         "repeat for several boxes. Default: table workspace -1,-0.30,-1,1,0.01,1")
    ap.add_argument("--no-bounds", action="store_true", help="do not filter landmarks by scene bounds")
    ap.add_argument("--min-pnp-landmarks", type=int, default=19,
                    help="frames whose PnP matches fewer 3D landmarks report tracking lost (0 = off)")
    ap.add_argument("--save", help="write .rrd instead of spawning the viewer")
    ap.add_argument("--save-map", metavar="DIR",
                    help="save the SLAM map to DIR (overwritten) plus DIR/alignment.json with the table alignment")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--arm", choices=["left", "right", "top"], default="left",
                    help="stereo pair to track: left or right wrist camera, or the fixed top camera")
    ap.add_argument("--no-images", action="store_true", help="skip logging images (smaller .rrd)")
    args = ap.parse_args()

    with open(os.path.join(args.data, "calibration.json")) as f:
        calib = json.load(f)
    w, h = calib["width"], calib["height"]
    K = np.array(calib["K"], dtype=np.float64)

    timestamps_s = np.load(os.path.join(args.data, "timestamps.npy"))
    if args.mask_br is None:
        args.mask_br = 0.0 if args.arm == "top" else 0.5
    # PnP input per frame = the frame's observations that have a 3D map landmark; Odometry.get_last_landmarks()
    # exports exactly that set (SolverSfMMulti::exportTracks uses the same map query as solveNextFrame).
    pnp_counts = []
    caps = [cv2.VideoCapture(p) for p in video_paths(args.data, args.arm)]
    for cap in caps:
        if not cap.isOpened():
            sys.exit("failed to open video")
    n = min(len(timestamps_s), *(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps))
    if args.max_frames:
        n = min(n, args.max_frames)

    masks, mask_box = None, None
    if args.mask_br > 0:
        # cuVSLAM masks: non-zero pixels are excluded from feature selection/tracking.
        x0, y0 = int(round(w * (1 - args.mask_br))), int(round(h * (1 - args.mask_br_h)))
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y0:, x0:] = 255
        masks = [mask, mask.copy()]
        mask_box = (x0, y0)
        print(f"mask: bottom-right x>={x0}, y>={y0} ({args.mask_br * 100:.0f}% of width, "
              f"{args.mask_br_h * 100:.0f}% of height) on both cameras")
    mask_range = None
    if args.mask_frames is None:
        args.mask_frames = "57,302" if args.arm == "right" else "all"
    if args.mask_frames != "all":
        a, b = (int(s) for s in args.mask_frames.split(","))
        mask_range = (a, b)
        print(f"mask applied on frames {a}..{b} only")

    # Table-aligned initial pose: R_world_from_cam0 goes into rig_from_camera (rig origin = left camera centre),
    # so cuVSLAM's world starts with Y pointing down along the table normal.
    R_align = np.eye(3)
    plane = None
    if args.align_table:
        normal, height, inliers, total = fit_table_plane(args.data, calib, masks, timestamps_s, args.plane_frames,
                                                         arm=args.arm, mask_range=mask_range)
        R_align = table_aligned_rotation(normal)
        plane = (height, (R_align @ inliers.T).T)
        print(f"table plane: {len(inliers)}/{total} landmarks within 1 cm over first {args.plane_frames} frames, "
              f"camera height {height:.4f} m, normal (cam0) {np.round(normal, 4)}")
        print("initial pose R_world_from_cam0 =\n" + np.array2string(R_align, precision=4, suppress_small=True))
    T_rig_cam = np.eye(4)
    T_rig_cam[:3, :3] = R_align

    # Scene bounds: given in the table frame, converted to cuVSLAM's odometry world (origin at the first camera,
    # table at y = +height), where the triangulator drops new landmarks outside every box.
    table_height = plane[0] if plane is not None else 0.0
    boxes_table = []
    if not args.no_bounds:
        for spec in args.bounds or ["-1,-0.30,-1,1,0.01,1"]:
            v = [float(s) for s in spec.split(",")]
            if len(v) != 6:
                sys.exit(f"--bounds needs 6 numbers, got {spec!r}")
            boxes_table.append((np.array(v[:3]), np.array(v[3:])))
    landmark_bounds = [
        cuvslam.Odometry.BoundingBox(min=(lo + [0, table_height, 0]).tolist(), max=(hi + [0, table_height, 0]).tolist())
        for lo, hi in boxes_table
    ]
    for lo, hi in boxes_table:
        print(f"landmark bounds (table frame): min {np.round(lo, 3)}, max {np.round(hi, 3)}")

    odom_cfg = cuvslam.Odometry.Config(
        async_sba=False,
        rectified_stereo_camera=True,
        enable_observations_export=True,
        enable_landmarks_export=True,
        enable_final_landmarks_export=True,
        use_denoising=args.blur,
        landmark_bounds=landmark_bounds,
        min_pnp_landmarks=args.min_pnp_landmarks,
    )
    print(f"minimum PnP landmarks: {args.min_pnp_landmarks}")
    slam_cfg = cuvslam.Slam.Config(sync_mode=True, map_cell_size=args.cell_size) if args.slam else None
    tracker = OdomSlamTracker(make_rig(calib, R_align), odom_cfg, slam_cfg, blur=args.blur)
    print(f"odometry blur (box3_prefilter per frame): {args.blur}")

    gt = load_ground_truth(args.data, n, args.arm)
    if gt is not None:
        gt = T_rig_cam @ gt  # first-camera frame -> the (possibly table-aligned) cuVSLAM world
        if args.align_table:
            g = np.load(os.path.join(args.data, "left_eye_poses.npz"))
            names = [str(x) for x in g["camera_names"]]
            T0 = g["T_world_from_camera"][0, names.index(gt_camera_name(args.arm))]
            up_true = R_align @ (T0[:3, :3].T @ np.array([0.0, 0.0, 1.0]))  # true table normal in our world
            tilt = np.degrees(np.arccos(np.clip(-up_true[1], -1, 1)))
            print(f"alignment check vs ground truth: table tilt {tilt:.2f} deg, "
                  f"height {plane[0]:.4f} m (true {T0[2, 3]:.4f} m)")
    setup_rerun(args, K, w, h)
    lsi = None
    if args.slam:
        cell = args.cell_size if args.cell_size > 0 else 4 * calib["baseline_m"]
        print(f"LSI cell size: {cell:.3f} m, loop-closure query volume: {(2 * LSI_QUERY_BIAS + 1) * cell:.2f} m cube")
        eyes = [np.zeros(3), R_align @ np.array(calib["right_eye_in_left_optical_m"])]
        lsi = LsiGridLogger(tracker, cell, eyes, fwd_in_rig=R_align[:, 2])
    if gt is not None:
        rr.log("world/gt_trajectory", rr.LineStrips3D([gt[:, :3, 3]], colors=[[0, 200, 0]], radii=0.002),
               static=True)
    # Table at zero level: everything under world/ is shifted by -height along Y (cuVSLAM's own world keeps its
    # origin at the first camera, which the LSI loop-closure query needs). Y is down, so the camera is at y < 0.
    table_shift = np.eye(4)
    if plane is not None:
        table_shift[1, 3] = -plane[0]
    rr.log("world", rr.Transform3D(translation=table_shift[:3, 3]), static=True)
    rr.log("table_frame/origin", rr.Arrows3D(
        vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        labels=["x", "y (down)", "z"]), static=True)
    if boxes_table:
        rr.log("table_frame/landmark_bounds", rr.Boxes3D(
            centers=[(lo + hi) / 2 for lo, hi in boxes_table], half_sizes=[(hi - lo) / 2 for lo, hi in boxes_table],
            colors=[[0, 220, 220]], labels=["landmark bounds"] * len(boxes_table),
            fill_mode=rr.components.FillMode.MajorWireframe, radii=0.002), static=True)
    if plane is not None:
        height, pts = plane
        c = pts.mean(0)
        rr.log("world/table_plane", rr.Boxes3D(
            centers=[[c[0], height, c[2]]], half_sizes=[[0.4, 0.0005, 0.4]], colors=[[120, 90, 40, 60]],
            fill_mode=rr.components.FillMode.Solid, labels=["table plane (fit)"]), static=True)
    mask_paths = ("world/cam_odom/left/mask", "right_image/mask")

    def log_mask_box(on):
        x0, y0 = mask_box
        for path in mask_paths:
            if on:
                rr.log(path, rr.Boxes2D(mins=[[x0, y0]], sizes=[[w - x0, h - y0]], colors=[[255, 0, 0]],
                                        labels=["masked"]))
            else:
                rr.log(path, rr.Clear(recursive=False))

    if mask_box is not None and mask_range is None:
        x0, y0 = mask_box
        for path in mask_paths:
            rr.log(path, rr.Boxes2D(mins=[[x0, y0]], sizes=[[w - x0, h - y0]], colors=[[255, 0, 0]],
                                    labels=["masked"]), static=True)

    est_frames, est_poses, slam_poses, failed = [], [], [], []
    for i in range(n):
        frames = []
        for cap in caps:
            ok, bgr = cap.read()
            if not ok:
                break
            conv = cv2.COLOR_BGR2RGB if args.rgb else cv2.COLOR_BGR2GRAY
            frames.append(np.ascontiguousarray(cv2.cvtColor(bgr, conv)))
        if len(frames) != 2:
            print(f"video ended at frame {i}")
            break

        ts_ns = int(round(timestamps_s[i] * 1e9))
        frame_masks = masks_for_frame(masks, mask_range, i)
        est, slam_pose = tracker.track(ts_ns, frames, masks=frame_masks)
        if mask_box is not None and mask_range is not None and (i == 0 or i in (mask_range[0], mask_range[1] + 1)):
            rr.set_time("frame", sequence=i)
            log_mask_box(frame_masks is not None)
            state = "on" if frame_masks is not None else "off"
            rr.log("events", rr.TextLog(f"mask {state} from frame {i}", level=rr.TextLogLevel.INFO))

        rr.set_time("frame", sequence=i)
        rr.set_time("time", duration=float(timestamps_s[i]))

        if est.world_from_rig is None:
            failed.append(i)
            # PnP input of the lost frame is still exported (before the odometry map reset)
            n_lms = len(tracker.odometry.get_last_landmarks()) if tracker.odometry.get_last_landmarks() else 0
            pnp_counts.append((i, n_lms))
            msg = f"tracking lost at frame {i} (PnP landmarks: {n_lms})"
            print("warning: " + msg)
            rr.log("events", rr.TextLog(msg, level=rr.TextLogLevel.WARN))
            continue

        pose = est.world_from_rig.pose
        T = pose_to_matrix(pose.translation, pose.rotation)  # world_from_rig (landmarks are in rig coords)
        T_cam = T @ T_rig_cam                                  # world_from_left_camera
        est_frames.append(i)
        est_poses.append(T_cam)
        if slam_pose is not None:
            slam_poses.append(pose_to_matrix(slam_pose.translation, slam_pose.rotation) @ T_rig_cam)
        if lsi is not None:
            # rig origin == left camera centre, so the camera translation is the LSI query centre
            lsi.log_query_volume(slam_poses[-1] if slam_poses else T_cam)
            if lsi.check_loop_closure(i) or i % args.lsi_every == 0:
                lsi.log_map()

        rr.log("world/cam_odom", rr.Transform3D(translation=T_cam[:3, 3], mat3x3=T_cam[:3, :3]))
        if slam_pose is not None:
            rr.log("world/cam_slam", rr.Transform3D(translation=slam_poses[-1][:3, 3], mat3x3=slam_poses[-1][:3, :3]))
        rr.log("world/trajectory", rr.LineStrips3D([[p[:3, 3] for p in est_poses]], colors=[[255, 80, 0]],
                                                   radii=0.002))
        if slam_poses:
            rr.log("world/slam_trajectory", rr.LineStrips3D([[p[:3, 3] for p in slam_poses]],
                                                            colors=[[0, 120, 255]], radii=0.002))
        if gt is not None:
            rr.log("world/gt_cam", rr.Transform3D(mat3x3=gt[i, :3, :3], translation=gt[i, :3, 3]))
            rr.log("world/gt_cam/axes", rr.Arrows3D(
                vectors=[[0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03]],
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]))

        obs = tracker.odometry.get_last_observations(0)
        if not args.no_images:
            rr.log("world/cam_odom/left/image", rr.Image(frames[0]).compress(jpeg_quality=75))
            rr.log("right_image", rr.Image(frames[1]).compress(jpeg_quality=75))
        rr.log("world/cam_odom/left/observations", rr.Points2D(
            [[o.u, o.v] for o in obs], colors=[color_from_id(o.id) for o in obs], radii=3))

        lms = tracker.odometry.get_last_landmarks()
        if lms:
            xyz = np.array([l.coords for l in lms])
            xyz_w = (T[:3, :3] @ xyz.T).T + T[:3, 3]
            rr.log("world/landmarks", rr.Points3D(xyz_w, colors=[color_from_id(l.id) for l in lms], radii=0.003))
        else:
            rr.log("world/landmarks", rr.Clear(recursive=False))  # don't let the previous frame's points linger

        pnp_counts.append((i, len(lms)))

        if i % 100 == 0:
            print(f"frame {i}/{n}: t=({pose.translation[0]:+.3f}, {pose.translation[1]:+.3f}, "
                  f"{pose.translation[2]:+.3f}) features={len(obs)}")


    # --- Metrics ---
    counts = np.array([c for _, c in pnp_counts])
    lines = [f"tracked {len(est_frames)}/{n} frames, failed {len(failed)}"]
    if len(counts):
        low = [f for f, c in pnp_counts if c < 20]
        lines.append(f"PnP landmarks per frame: min {counts.min()}, median {np.median(counts):.0f}, max {counts.max()}; "
                     f"{len(low)} frames with < 20")
    if gt is not None:
        lines += evaluate("odometry", est_frames, est_poses, gt)

    if args.slam:
        # Final (loop-closure-corrected) SLAM trajectory, matched to frames by timestamp.
        frame_by_ts = {int(round(t * 1e9)): i for i, t in enumerate(timestamps_s[:n])}
        s_frames, s_poses = [], []
        for ps in tracker.slam.get_all_slam_poses():
            i = frame_by_ts.get(ps.timestamp_ns)
            if i is not None:
                s_frames.append(i)
                s_poses.append(pose_to_matrix(ps.pose.translation, ps.pose.rotation) @ T_rig_cam)
        lc = tracker.slam.get_loop_closure_poses()
        lines.append(f"SLAM: {len(s_frames)} final poses, {len(lc)} loop closures")
        if lsi is not None:
            n_vox, n_kf, n_lm = lsi.log_map()
            lines.append(f"LSI: cell {lsi.cell:.3f} m, {n_vox} occupied cells, {n_kf} keyframes, {n_lm} map landmarks")
        if args.save_map:
            os.makedirs(args.save_map, exist_ok=True)
            saved = tracker.slam.save_map(args.save_map)
            ok = saved.wait(timeout=120) and saved.result()
            # The map's world frame is this session's odometry world: origin at the first left camera, rotated by
            # R_world_from_cam0 (table-aligned, Y down), table plane at y = table_height.
            with open(os.path.join(args.save_map, "alignment.json"), "w") as f:
                json.dump({"arm": args.arm, "R_world_from_cam0": R_align.tolist(), "table_height": table_height,
                           "cell_size": args.cell_size, "frames": n}, f, indent=2)
            lines.append(f"SLAM map {'saved' if ok else 'FAILED to save'} to {args.save_map}")
        if s_frames:
            rr.log("world/slam_trajectory", rr.LineStrips3D([[p[:3, 3] for p in s_poses]],
                                                            colors=[[0, 120, 255]], radii=0.002), static=True)
            if gt is not None:
                lines += evaluate("SLAM", s_frames, s_poses, gt)
    report = "\n".join(lines)
    print(report)
    rr.log("report", rr.TextDocument(report), static=True)


if __name__ == "__main__":
    main()
