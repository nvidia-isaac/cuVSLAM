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

"""Reads a saved cuVSLAM SLAM map (LMDB folder written by Slam.save_map) with the native `map_extractor` tool.

map_extractor (tools/map_extractor) opens the database with the library's own LMDB code, reconstructs landmark world
positions from the pose graph and writes keyframe poses, pose graph edges and landmarks to map.json. The binary is
looked up in --map-extractor / $CUVSLAM_MAP_EXTRACTOR / PATH.
"""
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation


def find_extractor(path=None):
    path = path or os.environ.get("CUVSLAM_MAP_EXTRACTOR") or shutil.which("map_extractor")
    if not path or not os.path.exists(path):
        raise FileNotFoundError("map_extractor not found: build it (make map_extractor) and pass --map-extractor or "
                                "set CUVSLAM_MAP_EXTRACTOR")
    return os.path.abspath(path)


def load_map(map_dir, extractor=None):
    """Returns dict: keyframes {id: 4x4 world_from_keyframe}, edges [(from, to)], landmark_ids (N,), points (N, 3)
    in the map's world frame, landmark_keyframes [[keyframe ids]]."""
    map_dir = os.path.abspath(map_dir)
    with tempfile.TemporaryDirectory() as tmp:  # map_extractor writes map.json into its working directory
        proc = subprocess.run([find_extractor(extractor), f"--map_path={map_dir}"], cwd=tmp, capture_output=True,
                              text=True)
        out = os.path.join(tmp, "map.json")
        if proc.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"map_extractor failed on {map_dir}:\n{proc.stdout}\n{proc.stderr}")
        with open(out) as f:
            data = json.load(f)
    keyframes = {}
    for p in data.get("poses", []):
        q, t = p["quaternion"], p["translation"]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
        T[:3, 3] = [t["x"], t["y"], t["z"]]
        keyframes[p["keyframe_id"]] = T
    lms = data.get("landmarks", [])
    return {
        "keyframes": keyframes,
        "edges": [(e["start"], e["end"]) for e in data.get("edges", [])],
        "landmark_ids": np.array([l["id"] for l in lms], dtype=np.int64),
        "points": np.array([[l["pose"]["x"], l["pose"]["y"], l["pose"]["z"]] for l in lms], dtype=np.float64
                           ).reshape(-1, 3),
        "landmark_keyframes": [l.get("keyframes", []) for l in lms],
    }
