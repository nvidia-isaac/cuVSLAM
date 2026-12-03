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

"""Visualizes a saved cuVSLAM SLAM map (LMDB folder) in Rerun: landmarks, keyframes and pose graph edges.

The database is read with the native map_extractor (see map_io.py). A map written by the map_merger tool has a
merge_info.json next to it; then landmarks and keyframes are coloured per source map and the edges that link the maps
are drawn in white. Otherwise landmarks are coloured by height above the table side (y).

Usage:
    python view_map.py --map maps/left                 # open the viewer
    python view_map.py --map merged --save merged.rrd  # record instead
"""
import argparse
import json
import os
import sys

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from map_io import load_map  # noqa: E402

GRID_SPACING = 0.01  # m; Rerun's default grid spacing is 0.1


def table_grid(info, map_dir):
    """Rerun line grid in the table plane (the low bound of the landmarks): y = table_height of the reference map, with
    GRID_SPACING cells. Without alignment.json/merge_info.json the grid stays at y = 0."""
    height, normal = 0.0, np.array([0.0, 1.0, 0.0])
    try:
        first = info["maps"][0] if info else {"path": map_dir}
        with open(os.path.join(first["path"], "alignment.json")) as f:
            table_h = json.load(f)["table_height"]
        T = np.array(first.get("ref_from_map", np.eye(4)))  # map frame -> frame of the merged map
        normal = T[:3, :3] @ normal
        height = float(normal @ (T[:3, :3] @ [0.0, table_h, 0.0] + T[:3, 3]))
    except (OSError, KeyError, ValueError):
        pass
    return rrb.archetypes.LineGrid3D(spacing=GRID_SPACING, plane=rr.components.Plane3D(normal=normal, distance=height))


def hidden_by_default(info, map_dir):
    """Blueprint overrides of the 3D view: pose graph edges and keyframe points start hidden (toggle them in the
    entity tree)."""
    hidden = {"map/pose_graph/edges": rrb.EntityBehavior(visible=False),
              "map/pose_graph/link_edges": rrb.EntityBehavior(visible=False)}
    names = [os.path.basename(os.path.normpath(x["path"])) for x in info["maps"]] if info else [
        os.path.basename(os.path.normpath(map_dir))]
    for name in names:
        hidden[f"map/keyframes/{name}"] = rrb.EntityBehavior(visible=False)
    return hidden


PALETTE = [[255, 140, 0], [0, 150, 255], [60, 200, 90], [220, 70, 200], [240, 220, 40], [0, 200, 200]]


def ranges_of(info, key, count_key):
    """[(first id, last id + 1)] per source map."""
    return [(m[key], m[key] + m[count_key]) for m in info["maps"]]


def source_colors(info):
    """{source map name: landmark colour} of a merged map, as log_map draws them (empty without merge_info)."""
    if not info:
        return {}
    return {os.path.basename(os.path.normpath(x["path"])): PALETTE[k % len(PALETTE)] for k, x in enumerate(info["maps"])}


def log_map(m, info, map_dir, point_radius=0.004):
    """Logs a loaded map (map_io.load_map) under map/: landmarks, keyframes, pose graph edges."""
    ids, pts = m["landmark_ids"], m["points"]
    kf_ids = sorted(m["keyframes"])
    if info:
        lm_ranges = ranges_of(info, "landmark_id_offset", "landmark_count")
        kf_ranges = ranges_of(info, "keyframe_id_offset", "keyframe_count")
        names = [os.path.basename(os.path.normpath(x["path"])) for x in info["maps"]]
    else:
        lm_ranges, kf_ranges, names = [(0, int(ids.max()) + 1 if len(ids) else 0)], [(0, max(kf_ids) + 1 if kf_ids else 0)], [os.path.basename(os.path.normpath(map_dir))]

    for k, ((lo, hi), name) in enumerate(zip(lm_ranges, names)):
        sel = (ids >= lo) & (ids < hi)
        if not sel.any():
            continue
        if info:
            colors = np.tile(PALETTE[k % len(PALETTE)], (int(sel.sum()), 1))
        else:  # by y: table side (largest y, Y is down) vs. above the table
            y = pts[sel, 1]
            t = (y - y.min()) / max(float(np.ptp(y)), 1e-6)
            colors = np.stack([255 * (1 - t), 120 + 100 * t, 255 * t], 1).astype(np.uint8)
        rr.log(f"map/landmarks/{name}", rr.Points3D(pts[sel], colors=colors, radii=point_radius), static=True)

    kf_color = {}
    for k, ((lo, hi), name) in enumerate(zip(kf_ranges, names)):
        mine = [i for i in kf_ids if lo <= i < hi]
        if not mine:
            continue
        color = PALETTE[k % len(PALETTE)] if info else [255, 255, 255]
        for kid in mine:
            kf_color[kid] = color
        poses = np.array([m["keyframes"][i] for i in mine])
        rr.log(f"map/keyframes/{name}", rr.Points3D(poses[:, :3, 3], colors=[color], radii=0.01), static=True)

    link = {(l["from_keyframe"], l["to_keyframe"]) for l in info.get("link_edges", [])} if info else set()
    strips = [[m["keyframes"][a][:3, 3], m["keyframes"][b][:3, 3]] for a, b in m["edges"]
              if (a, b) not in link and a in m["keyframes"] and b in m["keyframes"]]
    if strips:
        rr.log("map/pose_graph/edges", rr.LineStrips3D(strips, colors=[[160, 160, 160]], radii=0.0015), static=True)
    if link:
        rr.log("map/pose_graph/link_edges", rr.LineStrips3D(
            [[m["keyframes"][a][:3, 3], m["keyframes"][b][:3, 3]] for a, b in link], colors=[[255, 255, 255]],
            radii=0.003, labels=["map link"] * len(link)), static=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="map folder (data.mdb), e.g. written by Slam.save_map or map_merger")
    ap.add_argument("--map-extractor", default=None, help="path of the map_extractor binary")
    ap.add_argument("--save", default=None, help="write .rrd instead of spawning the viewer")
    ap.add_argument("--point-radius", type=float, default=0.004, help="landmark radius in metres")
    args = ap.parse_args()

    m = load_map(args.map, args.map_extractor)
    info = None
    info_path = os.path.join(args.map, "merge_info.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
    print(f"{args.map}: {len(m['keyframes'])} keyframes, {len(m['edges'])} edges, {len(m['points'])} landmarks"
          + (f", merged from {len(info['maps'])} maps" if info else ""))

    venv_bin = os.path.dirname(sys.executable)  # find the venv's rerun viewer when the venv is not activated
    if venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")
    rr.init(f"map_{os.path.basename(os.path.normpath(args.map))}", spawn=args.save is None)
    if args.save:
        rr.save(args.save)
    rr.send_blueprint(rrb.Blueprint(rrb.Spatial3DView(origin="/", name="map", overrides=hidden_by_default(info, args.map),
                                                      line_grid=table_grid(info, args.map)), rrb.TimePanel(state="collapsed")))
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)  # cuVSLAM map frames are Y-down
    rr.log("map/origin", rr.Arrows3D(vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
                                     colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]), static=True)

    log_map(m, info, args.map, args.point_radius)
    if args.save:
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
