## Install
The tool needs Python 3.12 to 3.14, which [uv](https://docs.astral.sh/uv/getting-started/installation/) provides
even where the system Python is older, such as on Ubuntu 22.04:

```bash
cd tools/ros/bag2edex
uv venv --seed --python '>=3.12,<3.15' .env
source .env/bin/activate
uv pip install --require-hashes -r requirements.txt
deactivate
```

`requirements.txt` is a hashed lock compiled from `requirements.in`, which holds the minimum versions; the lock's
header shows the command that regenerates it.

## Usage
Use the following commands to convert a ros2 bag to edex

```bash
cd tools/ros/bag2edex
source .env/bin/activate
python3 bag_to_edex.py <path_to_rosbag> <path_to_output_edex_file>
deactivate
```
