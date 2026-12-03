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

"""Aligns the landmark clouds of several saved SLAM maps (FPFH + RANSAC, then ICP) and writes one 4x4 matrix per map.

Each map lives in its own world frame (origin at its first camera, see alignment.json). The landmarks are read from the
map databases (via map_extractor, see map_io.py). The first map is the reference; for every other map the tool
estimates ref_from_map, so that  p_ref = ref_from_map @ p_map.

Pipeline, per map:
  1. Table normalization: the dominant plane of the landmarks (RANSAC) becomes y = 0 with its normal along +Y, which
     fixes gravity/tilt/height; the rest is yaw + a translation in the plane. Everything is derived from the landmarks.
  2. The plane landmarks carry no yaw information, so global registration uses the off-plane landmarks only.
     Initial poses come from FPFH features + RANSAC (Open3D, several seeds and voxel sizes) and from a grid of yaw
     starts with matched centroids. A start whose yaw/tilt is implausible for the normalization is dropped.
  3. Every start is refined by trimmed point-to-point ICP; the result with the most mutual nearest-neighbour landmark
     pairs within --score-gate wins, (height and tilt are already fixed by step 1; the plane landmarks would only drag yaw).

The output JSON is directly the config of the map_merger tool, with the ICP quality of each map. With --data, the true
transforms are computed from the recording's ground truth (trajectory.json of each map, left_eye_poses.npz) and the
errors are printed.

Usage:
    python align_maps.py --maps maps/top maps/left maps/right --out maps/merge.json [--data recording]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from map_io import load_map  # noqa: E402


def rigid_fit(src, dst):
    """R, t minimizing ||dst - (R src + t)||."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    return R, mu_d - R @ mu_s


def to_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def rigid_fit_yaw(src, dst):
    """R (rotation about +Y only), t minimizing ||dst - (R src + t)||."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    # rotation by theta about Y maps (x, z) -> (x cos + z sin, -x sin + z cos)
    theta = np.arctan2((a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]).sum() * -1.0, (a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]).sum())
    R = Rotation.from_rotvec([0.0, theta, 0.0]).as_matrix()
    return R, mu_d - R @ mu_s


def icp(src, tree, T0, gates, iters_per_gate=15, min_pairs=30, yaw_only=False):
    """Trimmed point-to-point ICP of src onto the cloud in `tree`. Returns T (dst_from_src) and the inlier count at the
    last gate. yaw_only: the rotation stays about +Y (clouds in the table frame, gravity already fixed)."""
    T = T0.copy()
    inliers = 0
    for gate in gates:
        for _ in range(iters_per_gate):
            moved = src @ T[:3, :3].T + T[:3, 3]
            dist, idx = tree.query(moved)
            keep = dist < gate
            inliers = int(keep.sum())
            if inliers < min_pairs:
                return T, inliers
            R, t = (rigid_fit_yaw if yaw_only else rigid_fit)(moved[keep], tree.data[idx[keep]])
            T = to_T(R, t) @ T
    return T, inliers


def fit_plane(P, iters=3000, inlier_m=0.01, seed=0):
    """Dominant plane of the landmarks: unit normal (flipped to the +Y side), a point on it, inlier mask."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-9:
            continue
        inl = np.abs((P - a) @ (n / length)) < inlier_m
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P[best]
    centre = Q.mean(0)
    n = np.linalg.svd(Q - centre)[2][-1]
    return (n if n[1] >= 0 else -n), centre, best


def table_normalization(P):
    """T (4x4) taking the map frame to the table frame: dominant plane = {y = 0}, its normal = +Y."""
    n, c, _ = fit_plane(P)
    v = np.cross(n, [0.0, 1.0, 0.0])
    s = np.linalg.norm(v)
    R = np.eye(3) if s < 1e-9 else Rotation.from_rotvec(v / s * np.arctan2(s, n @ [0.0, 1.0, 0.0])).as_matrix()
    return to_T(R, -R @ c)


def apply(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def mutual_pairs(src, ref, T, gate):
    """Landmark pairs that are each other's nearest neighbour within gate after moving src by T."""
    moved = apply(T, src)
    d1, i1 = cKDTree(ref).query(moved)
    d2, i2 = cKDTree(moved).query(ref)
    ok = (d1 < gate) & (d2[i1] < gate) & (i2[i1] == np.arange(len(moved)))
    return int(ok.sum())


def fpfh_ransac_candidates(src, dst, voxels, seeds, max_tilt_deg):
    import open3d as o3d
    reg = o3d.pipelines.registration

    def cloud(P):
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(P)
        return pc

    def features(P, voxel):
        pc = cloud(P).voxel_down_sample(voxel)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4, max_nn=30))
        return pc, reg.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 10, max_nn=100))

    candidates = []
    for voxel in voxels:
        s, fs = features(src, voxel)
        t, ft = features(dst, voxel)
        dist = voxel * 1.5
        for seed in range(seeds):
            o3d.utility.random.seed(seed)
            r = reg.registration_ransac_based_on_feature_matching(
                s, t, fs, ft, True, dist, reg.TransformationEstimationPointToPoint(False), 3,
                [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(dist)],
                reg.RANSACConvergenceCriteria(100000, 0.999))
            T = np.asarray(r.transformation)
            # both clouds are in the table frame: a plausible transform only turns about Y and slides in the plane
            tilt = np.degrees(np.arccos(np.clip(T[1, 1], -1, 1)))
            if tilt <= max_tilt_deg:
                candidates.append(("fpfh", T))
    return candidates


def align(src_all, dst_all, yaw_step_deg=10, voxels=(0.02, 0.03), seeds=10, score_gate=0.015, max_tilt_deg=10.0,
          plane_band_m=0.015, max_yaw_deg=180.0):
    """Returns (T, stats): src_all moved by T lies on dst_all; both in their own map frames."""
    T_s, T_d = table_normalization(src_all), table_normalization(dst_all)
    src_t, dst_t = apply(T_s, src_all), apply(T_d, dst_all)
    src = src_t[np.abs(src_t[:, 1]) > plane_band_m]  # off-plane landmarks: objects, they carry the yaw
    dst = dst_t[np.abs(dst_t[:, 1]) > plane_band_m]
    tree = cKDTree(dst)
    gates = (0.15, 0.08, 0.04, 0.025, 0.015)

    starts = fpfh_ransac_candidates(src, dst, voxels, seeds, max_tilt_deg)
    n_fpfh = len(starts)
    for yaw in np.arange(0, 360, yaw_step_deg):
        R0 = Rotation.from_rotvec(np.radians(yaw) * np.array([0.0, 1.0, 0.0])).as_matrix()
        starts.append(("grid", to_T(R0, dst.mean(0) - R0 @ src.mean(0))))

    best = None
    per_source = {}
    for source, T0 in starts:
        T, _ = icp(src, tree, T0, gates, yaw_only=True)
        if abs(np.degrees(Rotation.from_matrix(T[:3, :3]).as_rotvec()[1])) > max_yaw_deg:
            continue  # outside the yaw prior
        score = mutual_pairs(src, dst, T, score_gate)
        per_source[source] = max(per_source.get(source, 0), score)
        if best is None or score > best[0]:
            best = (score, T, source)
    if best is None:
        raise RuntimeError("no ICP result within the yaw prior")
    score, T, source = best
    T_total = np.linalg.inv(T_d) @ T @ T_s
    moved = apply(T_total, src_all)
    d, _ = cKDTree(dst_all).query(moved)
    stats = {"mutual_pairs": score, "mutual_gate_m": score_gate, "object_landmarks": [len(src), len(dst)],
             "best_start": source, "best_score_by_start": per_source, "fpfh_starts": n_fpfh,
             "landmarks_within_2cm": int((d < 0.02).sum()), "landmarks": int(len(src_all))}
    return T_total, stats


def true_ref_from_map(data_dir, map_dirs):
    """Ground-truth ref_from_map of every map from the recording's poses: a map's frame is its first left camera
    rotated by the table alignment (trajectory.json holds the camera ground truth already expressed in that frame)."""
    from track_yam_wrist import gt_camera_name
    npz = np.load(os.path.join(data_dir, "left_eye_poses.npz"))
    names = [str(x) for x in npz["camera_names"]]
    M = []
    for d in map_dirs:
        with open(os.path.join(d, "alignment.json")) as f:
            arm = json.load(f)["arm"]
        with open(os.path.join(d, "trajectory.json")) as f:
            gt_map = np.array(json.load(f)["ground_truth_world_from_left_camera"])
        W = npz["T_world_from_camera"][:, names.index(gt_camera_name(arm))]
        M.append(gt_map[0] @ np.linalg.inv(W[0]))  # map_from_world
    return [M[0] @ np.linalg.inv(m) for m in M]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", required=True, help="map folders; the first one is the reference")
    ap.add_argument("--out", required=True, help="output JSON (map_merger config)")
    ap.add_argument("--map-extractor", default=None, help="path of the map_extractor binary")
    ap.add_argument("--yaw-step", type=float, default=10.0, help="degrees between the yaw starts of ICP")
    ap.add_argument("--fpfh-seeds", type=int, default=10, help="RANSAC seeds per FPFH voxel size (0 = no FPFH starts)")
    ap.add_argument("--score-gate", type=float, default=0.015, help="distance gate (m) of the mutual-pair score")
    ap.add_argument("--max-yaw-deg", type=float, default=180.0,
                    help="yaw prior: reject alignments that turn the map by more than this about the vertical axis "
                         "(default 180 = no prior)")
    ap.add_argument("--gt-out", default=None, help="with --data: also write the ground truth transforms as a merge "
                                                   "config (a reference to validate the merge itself)")
    ap.add_argument("--data", default=None, help="recording folder: also report the error against ground truth")
    args = ap.parse_args()

    maps = [load_map(d, args.map_extractor) for d in args.maps]
    for d, m in zip(args.maps, maps):
        print(f"{d}: {len(m['keyframes'])} keyframes, {len(m['points'])} landmarks")
    ref = maps[0]["points"]
    result = [{"path": args.maps[0], "ref_from_map": np.eye(4).tolist()}]
    estimated = [np.eye(4)]
    for d, m in zip(args.maps[1:], maps[1:]):
        T, stats = align(m["points"], ref, args.yaw_step, seeds=args.fpfh_seeds, score_gate=args.score_gate,
                        max_yaw_deg=args.max_yaw_deg)
        estimated.append(T)
        yaw = np.degrees(Rotation.from_matrix(T[:3, :3]).as_rotvec()[1])
        print(f"{d} -> {args.maps[0]}: yaw {yaw:.2f} deg, t {np.round(T[:3, 3], 4)}, "
              f"{stats['mutual_pairs']} mutual pairs (<{stats['mutual_gate_m'] * 100:.0f} cm) from a {stats['best_start']} start, "
              f"best score per start {stats['best_score_by_start']}")
        result.append({"path": d, "ref_from_map": T.tolist(), "icp": stats})
    if args.data:
        for d, T, T_true in zip(args.maps[1:], estimated[1:], true_ref_from_map(args.data, args.maps)[1:]):
            dT = np.linalg.inv(T_true) @ T
            print(f"[ground truth] {d}: rotation error {np.degrees(Rotation.from_matrix(dT[:3, :3]).magnitude()):.3f} deg, "
                  f"translation error {np.linalg.norm(dT[:3, 3]) * 100:.2f} cm")
    if args.data and args.gt_out:
        gt = [{"path": d, "ref_from_map": T.tolist()} for d, T in zip(args.maps, true_ref_from_map(args.data, args.maps))]
        with open(args.gt_out, "w") as f:
            json.dump({"maps": gt}, f, indent=2)
        print(f"wrote ground truth config {args.gt_out}")
    with open(args.out, "w") as f:
        json.dump({"maps": result}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
