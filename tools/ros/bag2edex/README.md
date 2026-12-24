## Install
The tool needs Python 3.12 to 3.14, as declared in `pyproject.toml`.
[uv](https://docs.astral.sh/uv/getting-started/installation/) creates `.venv` with such a Python, downloading one
where the system has none (such as Ubuntu 22.04), and installs exactly the dependencies locked in `uv.lock`:

```bash
cd tools/ros/bag2edex
uv sync
```

## Usage
Use the following commands to convert a ros2 bag to edex

```bash
cd tools/ros/bag2edex
uv run bag_to_edex.py <path_to_rosbag> <path_to_output_edex_file>
```
