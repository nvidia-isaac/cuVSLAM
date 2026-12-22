## Install
The tool needs Python 3.12 to 3.14, as declared in `pyproject.toml`.
[uv](https://docs.astral.sh/uv/getting-started/installation/) creates `.venv` with such a Python, downloading one
where the system has none (such as Ubuntu 22.04), and installs exactly the dependencies locked in `uv.lock`:

```bash
cd tools/ros/edex2bag
uv sync
```

## Convert edex -> ros2 bag

```bash
cd tools/ros/edex2bag
uv run edex_to_bag.py <path_to_output_edex_file> <path_to_rosbag>
```
