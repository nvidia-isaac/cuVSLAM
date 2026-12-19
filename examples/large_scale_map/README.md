# Tutorial: Large-Scale Maps, Map in Memory vs Connected Mode

By default SLAM keeps its map in memory, and `save_map` writes a copy of it to disk. In connected mode, enabled with
`slam.map_path`, the session writes the map to a memory-mapped LMDB file as it maps: landmark descriptors, the
bulk of the map, move there as landmarks leave view, and `flush_map` writes the rest. A later run attaches to the same
map and extends it in place. This tutorial runs both modes on KITTI sequence 02, the longest with ground truth at
5 km, and prints the difference. Each mode takes two runs:

1. `map`: map the whole sequence
2. `extend`: a later run localizes in that map at frame 0 and tracks the whole sequence again, mapping into it

## Get the Data

Download the [KITTI odometry data set](http://www.cvlibs.net/datasets/kitti/eval_odometry.php) (grayscale, 22 GB;
registration needed) and unpack sequence 02 so that `examples/large_scale_map/dataset/sequences/02` holds `calib.txt`,
`times.txt`, `image_0` and `image_1`, or pass its folder with `--sequence`. The runs write their maps to
`cuvslam_large_scale_map` in the system's temporary folder, `/tmp` on Linux, which a reboot may clear.

## Set Up

Install PyCuVSLAM and the example dependencies as the [examples README](../README.md#prerequisites) describes.

## Run

```bash
cd examples/large_scale_map
python3 large_scale_map.py memory map
python3 large_scale_map.py memory extend
python3 large_scale_map.py connected map
python3 large_scale_map.py connected extend
```

`extend` needs the `map` run of its mode first. `map` starts its map over, but `connected extend` changes the
`connected` map, so run `connected map` again before repeating it. Each run prints one line. On a desktop with an
RTX 4090 and cuVSLAM 18.0, sequence 02 gave:

```text
memory map: heap 668 MiB, mapped files 227 MiB | map on disk 0 MiB while mapping, 811 MiB in /tmp/cuvslam_large_scale_map/memory
memory extend: heap 604 MiB, mapped files 1039 MiB | map on disk 811 MiB while mapping, 1346 MiB in /tmp/cuvslam_large_scale_map/memory_extended
connected map: heap 341 MiB, mapped files 922 MiB | map on disk 695 MiB while mapping, 741 MiB in /tmp/cuvslam_large_scale_map/connected
connected extend: heap 402 MiB, mapped files 1364 MiB | map on disk 1140 MiB while mapping, 1193 MiB in /tmp/cuvslam_large_scale_map/connected
```

`extend` maps the same route again, and `slam.max_pose_graph_nodes=0` keeps those keyframes too, so the map grows by about two
thirds.

## What to Compare

- **Heap memory** (`RssAnon`): lower in connected mode, because landmark descriptors move to the map file.
- **Mapped files** (`RssFile`): the shared libraries, which are all of `memory map`'s, plus the pages of a map file the
  session has read: its own in connected mode, and the loaded map in `extend`. Heap plus mapped files is higher in
  connected mode, but the operating system can drop mapped pages under memory pressure and read them again from disk;
  it can't drop heap.
- **Map on disk**: `memory map` writes nothing until `save_map`, and `memory extend` reads the map it loaded from disk.
  In connected mode the map file grows as the session maps.
- **Extending**: `connected extend` localizes with `attach=True` and writes into the `connected` folder;
  `memory extend` can't overwrite the map it loaded, so it saves a new copy, `memory_extended`.

[doc/large_scale_map.md](../../doc/large_scale_map.md) explains how connected mode works, its rules and its limits.
