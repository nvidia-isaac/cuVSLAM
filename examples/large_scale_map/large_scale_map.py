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

"""Map in memory or in connected mode: map a KITTI sequence, then keep mapping in that map in a later run."""
import argparse
import os
import tempfile

import numpy as np
from PIL import Image

import cuvslam

here = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', choices=['memory', 'connected'], help='where the session keeps the map')
parser.add_argument('run', choices=['map', 'extend'],
                    help='map the sequence, or localize in that map at frame 0 and track the sequence again in it')
parser.add_argument('--sequence', default=os.path.join(here, 'dataset', 'sequences', '02'))
args = parser.parse_args()

# KITTI stereo rig: calib.txt rows P0 and P1 are the rectified left and right projection matrices
projections = np.loadtxt(os.path.join(args.sequence, 'calib.txt'), usecols=range(1, 13), max_rows=2).reshape(2, 3, 4)
size = Image.open(os.path.join(args.sequence, 'image_0', '000000.png')).size
cameras = [cuvslam.Camera(), cuvslam.Camera()]
for camera, projection in zip(cameras, projections):
    camera.size = size
    camera.focal = [projection[0][0], projection[1][1]]
    camera.principal = [projection[0][2], projection[1][2]]
cameras[1].rig_from_camera.translation[0] = -projections[1][0][3] / projections[1][0][0]  # stereo baseline
rig = cuvslam.Rig(cameras)
timestamps = [int(float(seconds) * 1e9) for seconds in open(os.path.join(args.sequence, 'times.txt'))]


def frames():
    for i in range(len(timestamps)):
        images = [np.asarray(Image.open(os.path.join(args.sequence, f'image_{cam}', f'{i:06}.png'))) for cam in (0, 1)]
        yield timestamps[i], images


def mib(folder):
    return sum(os.path.getsize(os.path.join(folder, name)) for name in os.listdir(folder)) // 2**20


maps = os.path.join(tempfile.gettempdir(), 'cuvslam_large_scale_map')  # kept between runs, out of the source tree
os.makedirs(maps, exist_ok=True)
map_dir = os.path.join(maps, args.mode)
odom_cfg = cuvslam.Odometry.Config(async_sba=False, rectified_stereo_camera=True)
slam_cfg = cuvslam.Slam.Config(sync_mode=True, max_map_size=0)  # 0 keeps every keyframe, in both modes
if args.mode == 'connected' and args.run == 'map':
    slam_cfg.map_path = map_dir  # connected mode: the session maps into an LMDB map file in this folder
tracker = cuvslam.Tracker(rig, cuvslam.Tracker.Mode.OdometryWithSlamOffline, odom_cfg, slam_cfg)

if args.run == 'map':
    for timestamp, images in frames():
        tracker.track(timestamp, images)
    out_dir = map_dir
else:
    # A later run sets no map_path, which would delete the map. It localizes in the map at frame 0, where the map
    # starts, and tracks the whole sequence again; with attach=True it maps into the loaded folder.
    settings = cuvslam.Slam.LocalizationSettings(horizontal_search_radius=1., vertical_search_radius=0.5,
                                                 horizontal_step=0.25, vertical_step=0.25, angular_step_rads=0.03)
    for i, (timestamp, images) in enumerate(frames()):
        tracker.track(timestamp, images)
        if i == 0:
            request = tracker.slam.localize_in_map(map_dir, timestamp, cuvslam.Pose(), images, settings,
                                                   attach=args.mode == 'connected')
            if request.result() is None:
                raise SystemExit(f'Not localized in {map_dir}: {request.error_message}')
    out_dir = map_dir if args.mode == 'connected' else map_dir + '_extended'  # SaveMap can't overwrite a loaded map

status = dict(line.split(':', 1) for line in open('/proc/self/status'))
heap, mapped = (int(status[key].split()[0]) // 1024 for key in ('RssAnon', 'RssFile'))
# The map folder the session uses while mapping: its own map file, or the map it loaded; a new map in memory has none
on_disk = 0 if (args.mode, args.run) == ('memory', 'map') else mib(map_dir)

if args.mode == 'memory':
    written = tracker.slam.save_map(out_dir).result()  # writes the session's map, with any map it loaded
else:
    written = tracker.slam.flush_map().result()  # descriptors are on disk already; this writes the rest of the map
if not written:
    raise SystemExit(f'Map not written to {out_dir}')
print(f'{args.mode} {args.run}: heap {heap} MiB, mapped files {mapped} MiB | '
      f'map on disk {on_disk} MiB while mapping, {mib(out_dir)} MiB in {out_dir}')
