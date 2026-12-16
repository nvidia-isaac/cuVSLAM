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

import argparse
import json
import os
import tempfile
import unittest

import cuvslam as vslam
import data_gen as data

TrackerMode = vslam.Tracker.Mode
OFFLINE_ODOMETRY = {"odometry.sba.async": False}

# The fields of the removed Odometry.Config and Slam.Config, which became these keys.
FORMER_CONFIG_KEYS = (
    "odometry.odometry_mode",
    "odometry.sof.multicam_mode",
    "odometry.use_gpu",
    "odometry.sba.async",
    "odometry.use_prediction",
    "odometry.sof.box3_prefilter",
    "odometry.sof.rectified_stereo_camera",
    "odometry.enable_observations_export",
    "odometry.enable_landmarks_export",
    "odometry.enable_final_landmarks_export",
    "odometry.max_frame_delta_s",
    "odometry.debug_dump_directory",
    "odometry.debug_imu_mode",
    "odometry.sof.min_depth",
    "odometry.sof.max_depth",
    "odometry.rgbd_settings.depth_scale_factor",
    "odometry.rgbd_settings.depth_camera_id",
    "odometry.rgbd_settings.enable_depth_stereo_tracking",
    "odometry.multisensor_settings.depth_camera_ids",
    "odometry.multisensor_settings.depth_scale_factor",
    "odometry.multisensor_settings.enable_depth_stereo_tracking",
    "slam.map_path",
    "slam.use_gpu",
    "slam.reproduce_mode",
    "slam.enable_reading_internals",
    "slam.planar_constraints",
    "slam.gt_align_mode",
    "slam.spatial_index_options.cell_size",
    "slam.max_landmarks_distance",
    "slam.max_pose_graph_nodes",
    "slam.throttling_time_ms",
    "slam.retention_time_ms",
    "slam.delay_warning_queue_size",
    "slam.vpr_options.enabled",
    "slam.vpr_options.model_path",
    "slam.vpr_options.score_threshold",
    "slam.vpr_options.vocabulary_path",
    "slam.vpr_options.min_training_keyframes",
    "slam.vpr_options.max_training_keyframes",
    "slam.loop_closure_solver_type",
)


class TestParams(unittest.TestCase):

    def setUp(self):
        self.rig = vslam.Rig(data.generate_stereo_camera(640, 480))

    def test_schema_lists_keys_with_their_description(self):
        schema = vslam.param_schema()
        tracks = schema["odometry.sof.num_desired_tracks"]
        self.assertEqual(tracks["type"], "int")
        self.assertEqual(tracks["default"], 450)
        self.assertTrue(tracks["dynamic"])
        self.assertFalse(schema["odometry.use_gpu"]["dynamic"])
        self.assertEqual(schema["odometry.sof.tracker"]["values"], ["lk", "klt", "lk_horizontal", "klt_horizontal"])
        self.assertIn("slam.max_pose_graph_nodes", schema)
        self.assertIn("odometry.kf.survivor_from_last", vslam.param_help("odometry.kf"))

    def test_schema_has_every_former_config_key(self):
        # Each field of the removed Config classes is a key of the same name, so the public names stay stable.
        schema = vslam.param_schema()
        self.assertEqual([key for key in FORMER_CONFIG_KEYS if key not in schema], [])
        # The values of the removed enums; the odometry ones in the order of their old numbers
        self.assertEqual(schema["odometry.odometry_mode"]["values"],
                         ["multicamera", "inertial", "rgbd", "mono", "multisensor"])
        self.assertEqual(schema["odometry.sof.multicam_mode"]["values"], ["performance", "precision", "moderate"])
        self.assertLessEqual({"two_steps_easy", "vpr"}, set(schema["slam.loop_closure_solver_type"]["values"]))

    def test_constructor_applies_params_after_the_python_defaults(self):
        odometry = vslam.Odometry(self.rig, params={"odometry.sof.num_desired_tracks": 300,
                                                    "odometry.enable_observations_export": False,
                                                    "slam.max_pose_graph_nodes": 50})
        params = odometry.get_params()
        self.assertEqual(params["odometry.sof.num_desired_tracks"], 300)
        self.assertFalse(params["odometry.enable_observations_export"])
        self.assertTrue(params["odometry.enable_landmarks_export"])
        self.assertNotIn("slam.max_pose_graph_nodes", params)

    def test_invalid_params_raise_value_error(self):
        for params in ({"odometry.sof.num_desired_trackz": 300}, {"slam.max_map_sise": 1},
                       {"odometry.kf.survivor_from_last": 150}, {"odometry.sof.tracker": "fast"}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                vslam.Odometry(self.rig, params={**OFFLINE_ODOMETRY, **params})

    def test_set_params_changes_only_dynamic_keys(self):
        odometry = vslam.Odometry(self.rig, OFFLINE_ODOMETRY)
        odometry.set_params({"odometry.kf.survivor_from_last": 50.5, "odometry.sba.use_sba_winsorizer": True})
        params = odometry.get_params()
        self.assertEqual(params["odometry.kf.survivor_from_last"], 50.5)
        self.assertTrue(params["odometry.sba.use_sba_winsorizer"])
        with self.assertRaisesRegex(ValueError, "set at start"):
            odometry.set_params({"odometry.use_gpu": False})

    def test_set_params_applies_the_values_before_one_that_does_not_convert(self):
        odometry = vslam.Odometry(self.rig, OFFLINE_ODOMETRY)
        for tracks, bad in ((600, float("nan")), (700, object())):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    odometry.set_params({"odometry.sof.num_desired_tracks": tracks, "odometry.sba.num_sba_frames": bad})
                self.assertEqual(odometry.get_params()["odometry.sof.num_desired_tracks"], tracks)
        # An error among the values before it is reported first.
        with self.assertRaisesRegex(ValueError, "set at start"):
            odometry.set_params({"odometry.use_gpu": False, "odometry.sba.num_sba_frames": float("nan")})

    def test_tracker_routes_keys_by_component(self):
        tracker = vslam.Tracker(self.rig, TrackerMode.OdometryWithSlamOffline,
                                params={"odometry.sof.num_desired_tracks": 300, "slam.max_pose_graph_nodes": 40})
        params = tracker.get_params()
        self.assertEqual(params["odometry.sof.num_desired_tracks"], 300)
        self.assertEqual(params["slam.max_pose_graph_nodes"], 40)
        tracker.set_params({"odometry.sof.num_desired_tracks": 200})
        self.assertEqual(tracker.get_params()["odometry.sof.num_desired_tracks"], 200)

        odometry_only = vslam.Tracker(self.rig, TrackerMode.OdometryOnlyOffline)
        with self.assertRaisesRegex(ValueError, "belongs to slam"):
            odometry_only.set_params({"slam.max_pose_graph_nodes": 40})

    def test_resolve_params_and_argument_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = os.path.join(tmp, "profile.json")
            with open(profile, "w") as f:
                json.dump({"odometry": {"sof": {"num_desired_tracks": 600}}, "slam.max_pose_graph_nodes": 20}, f)

            parser = argparse.ArgumentParser()
            vslam.utils.add_param_arguments(parser)
            args = parser.parse_args(["--profile", profile, "--set", "odometry.sof.num_desired_tracks=700",
                                      "--set", "odometry.sof.tracker=klt"])
            params = vslam.utils.params_from_args(args)

        self.assertEqual(params, {"odometry.sof.num_desired_tracks": 700, "slam.max_pose_graph_nodes": 20,
                                  "odometry.sof.tracker": "klt"})
        self.assertEqual(vslam.resolve_params(sets=["odometry.sof.ransac_filter=true"]),
                         {"odometry.sof.ransac_filter": True})
        with self.assertRaises(ValueError):
            vslam.resolve_params(sets=["odometry.no_such_key=1"])


if __name__ == "__main__":
    unittest.main()
