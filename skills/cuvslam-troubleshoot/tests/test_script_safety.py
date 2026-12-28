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

"""Exercise ROS helper safety boundaries with minimal ROS interface doubles."""

import importlib.util
from pathlib import Path
import stat
import sys
import types
import unittest
from unittest.mock import Mock, patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(filename, parameters=None):
    parameters = parameters or {}

    class Node:
        def __init__(self, *args, **kwargs):
            self.defaults = {}

        def declare_parameter(self, name, value):
            self.defaults[name] = value

        def get_parameter(self, name):
            return types.SimpleNamespace(value=parameters.get(name, self.defaults[name]))

        def create_subscription(self, *args):
            return Mock()

        def create_publisher(self, *args):
            return Mock()

        def create_timer(self, *args):
            return Mock()

        def get_logger(self):
            return Mock()

    class LaunchConfiguration:
        def __init__(self, name):
            self.name = name

        def perform(self, context):
            return context[self.name]

    class Parameter:
        Type = types.SimpleNamespace(BOOL=bool)

        def __init__(self, *args):
            pass

    modules = {}
    interfaces = {
        "rclpy": {}, "rclpy.node": {"Node": Node}, "rclpy.parameter": {"Parameter": Parameter},
        "sensor_msgs": {}, "sensor_msgs.msg": {"Image": object},
        "geometry_msgs": {}, "geometry_msgs.msg": {"PoseStamped": object},
        "launch": {"LaunchDescription": Mock()}, "launch.actions": {name: Mock() for name in
            ("DeclareLaunchArgument", "ExecuteProcess", "OpaqueFunction", "TimerAction")},
        "launch.substitutions": {"LaunchConfiguration": LaunchConfiguration},
        "launch_ros": {}, "launch_ros.actions": {"ComposableNodeContainer": Mock()},
        "launch_ros.descriptions": {"ComposableNode": Mock()},
    }
    for name, attrs in interfaces.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        modules[name] = module
    spec = importlib.util.spec_from_file_location("helper_under_test", SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class RateValidationTests(unittest.TestCase):
    def test_valid_relay_and_launch_rates_are_accepted(self):
        script = load_script("stereo_image_throttle.py", {"target_hz": 60.0})
        script.StereoThrottle()
        script = load_script("isaac_ros_visual_slam_realsense_bag_vio_throttled.launch.py")
        actions = script._launch_setup(dict(target_hz="60", rate="0.05", bag_path="bag", pose_diff_file="out.csv"))
        self.assertEqual(len(actions), 4)
        params = script.ComposableNode.call_args.kwargs["parameters"][0]
        self.assertEqual(params["image_jitter_threshold_ms"], 50.0)

    def test_relay_rejects_invalid_rates_before_ros_timer_creation(self):
        for rate in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(rate=rate):
                script = load_script("stereo_image_throttle.py", {"target_hz": rate})
                with self.assertRaisesRegex(ValueError, "target_hz must be finite"):
                    script.StereoThrottle()

    def test_throttled_launch_rejects_invalid_target_and_playback_rates(self):
        script = load_script("isaac_ros_visual_slam_realsense_bag_vio_throttled.launch.py")
        for name in ("target_hz", "rate"):
            for value in ("0", "-1", "nan", "inf"):
                with self.subTest(name=name, value=value):
                    context = dict(target_hz="60", rate="1", bag_path="bag", pose_diff_file="out.csv")
                    context[name] = value
                    with self.assertRaisesRegex(ValueError, f"{name} must be finite"):
                        script._launch_setup(context)


class RecorderOutputTests(unittest.TestCase):
    def test_launch_dump_directory_is_private(self):
        script = load_script("isaac_ros_visual_slam_realsense_bag.launch.py")
        path = None
        try:
            script.generate_launch_description()
            for call in script.DeclareLaunchArgument.call_args_list:
                if call.args == ("debug_dump_path",):
                    path = Path(call.kwargs["default_value"])
            self.assertIsNotNone(path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700)
        finally:
            if path is not None:
                path.rmdir()

    def test_default_csv_is_private_unique_and_reported(self):
        script = load_script("vo_pose_diff_recorder.py")
        nodes = []
        paths = []
        try:
            for _ in range(2):
                node = script.VoPoseDiffRecorder(None)
                nodes.append(node)
                path = Path(node._output_path)
                paths.append(path)
                self.assertTrue(path.is_file())
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                self.assertEqual(path.read_text(), "frame_id,timestamp_ns,translation_diff_m\n")
            self.assertNotEqual(paths[0], paths[1])
        finally:
            for node in nodes:
                node._file.close()
            for path in paths:
                path.unlink()


if __name__ == "__main__":
    unittest.main()
