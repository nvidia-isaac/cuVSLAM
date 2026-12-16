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
import builtins
import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from cuvslam_tools.tracker import cli


def _tracker_parser() -> argparse.ArgumentParser:
    """Build the parser cuvslam_tracker uses."""
    parser = argparse.ArgumentParser(prog="cuvslam_tracker")
    cli.add_tracker_arguments(parser)
    cli.add_loop_closure_arguments(parser)
    return parser


class TestTrackerCli(unittest.TestCase):
    def setUp(self):
        # Hide the caller's CUVSLAM_ANYLOC_ENGINE, the --vpr_model_path default.
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("CUVSLAM_ANYLOC_ENGINE", None)

    def test_help_parser_does_not_import_cuvslam_bindings(self):
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "cuvslam":
                raise AssertionError("cuvslam should not be imported while building tracker help")
            return original_import(name, *args, **kwargs)

        parser = argparse.ArgumentParser(prog="cuvslam_tracker")
        with mock.patch.object(builtins, "__import__", side_effect=guarded_import):
            cli.add_tracker_arguments(parser)
            cli.add_loop_closure_arguments(parser)
            with self.assertRaises(SystemExit) as cm:
                parser.parse_args(["--help"])

        self.assertEqual(cm.exception.code, 0)

    def test_tracker_parser_gives_the_parameter_values_of_the_modes(self):
        parser = _tracker_parser()

        args = parser.parse_args([])

        self.assertEqual(args.multicam_mode, "performance")
        self.assertEqual(args.odometry_mode, "multicamera")
        self.assertEqual(args.loop_closure_mode, "lsi")
        self.assertFalse(args.use_vpr)
        self.assertEqual(args.vpr_model_path, "")
        self.assertEqual(args.vpr_vocabulary_path, "", "no flag leaves each session fitting its own")
        self.assertIsNone(args.max_map_size, "no flag leaves the SLAM default in place")

    def test_loop_closure_and_vpr_flags_are_settable(self):
        parser = _tracker_parser()

        args = parser.parse_args([
            "--loop_closure_mode", "vpr",
            "--use_vpr", "true",
            "--vpr_model_path", "/tmp/anyloc.engine",
            "--vpr_vocabulary_path", "/tmp/kitti.vocabulary",
            "--max_map_size", "0",
        ])

        self.assertEqual(args.loop_closure_mode, "vpr")
        self.assertTrue(args.use_vpr)
        self.assertEqual(args.vpr_model_path, "/tmp/anyloc.engine")
        self.assertEqual(args.vpr_vocabulary_path, "/tmp/kitti.vocabulary")
        self.assertEqual(args.max_map_size, 0)

    def test_loop_closure_and_vpr_modes_are_case_insensitive(self):
        # Docs spell the modes like the binding enums, e.g. VPR.
        for flag, value in (("--loop_closure_mode", "LSI"), ("--loop_closure_mode", "VPR"), ("--loop_closure_mode", "Vpr")):
            with self.subTest(flag=flag, value=value):
                args = _tracker_parser().parse_args([flag, value])

                self.assertEqual(getattr(args, flag.lstrip("-")), value.lower())

    def test_loop_closure_mode_rejects_unknown_values(self):
        parser = _tracker_parser()

        with self.assertRaises(SystemExit):
            parser.parse_args(["--loop_closure_mode", "not_a_mode"])

    def _main_usage_error(self, argv: list) -> str:
        """Run cli.main, expect a usage error before tracking, and return stderr."""
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name in ("cuvslam", "cuvslam_tools.tracker.runner"):
                raise AssertionError(f"{name} was imported, so the arguments were not rejected before tracking")
            return original_import(name, *args, **kwargs)

        stderr = io.StringIO()
        with mock.patch.object(builtins, "__import__", side_effect=guarded_import), contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as cm:
                cli.main(argv)

        self.assertEqual(cm.exception.code, 2)
        return stderr.getvalue()

    def test_vpr_loop_closure_without_a_backend_fails_before_tracking(self):
        error = self._main_usage_error(["--dataset", "seq", "--use_slam", "true", "--loop_closure_mode", "vpr"])

        self.assertIn("needs place recognition", error)
        self.assertIn("--use_vpr", error)

    def test_negative_max_map_size_fails_before_tracking(self):
        error = self._main_usage_error(["--dataset", "seq", "--use_slam", "true", "--max_map_size", "-1"])

        self.assertIn("--max_map_size", error)

    def test_anyloc_without_a_model_file_fails_before_tracking(self):
        for flags in (["--use_vpr", "true"], ["--use_vpr", "true", "--vpr_model_path", "/nonexistent/anyloc.engine"]):
            with self.subTest(flags=flags):
                error = self._main_usage_error(["--dataset", "seq", "--use_slam", "true", *flags])

                self.assertIn("--vpr_model_path", error)
                self.assertIn("anyloc_engine", error)

    def test_vpr_vocabulary_without_place_recognition_fails_before_tracking(self):
        for flags in (["--vpr_vocabulary_path", "kitti.vocabulary"],
                      ["--use_slam", "true", "--vpr_vocabulary_path", "kitti.vocabulary"]):
            with self.subTest(flags=flags):
                error = self._main_usage_error(["--dataset", "seq", *flags])

                self.assertIn("--vpr_vocabulary_path needs place recognition", error)
                self.assertIn("--use_vpr true", error)

    def test_missing_vpr_vocabulary_fails_before_tracking(self):
        with tempfile.NamedTemporaryFile(suffix=".engine") as model:
            error = self._main_usage_error(["--dataset", "seq", "--use_slam", "true", "--use_vpr", "true",
                                            "--vpr_model_path", model.name,
                                            "--vpr_vocabulary_path", "/nonexistent/kitti.vocabulary"])

        self.assertIn("/nonexistent/kitti.vocabulary is not a file", error)
        self.assertIn("cuvslam_vpr_vocabulary", error)

    def test_vpr_model_path_defaults_to_cuvslam_anyloc_engine(self):
        with mock.patch.dict(os.environ, {"CUVSLAM_ANYLOC_ENGINE": "/build/bin/anyloc.engine"}):
            args = _tracker_parser().parse_args([])

        self.assertEqual(args.vpr_model_path, "/build/bin/anyloc.engine")

    def test_anyloc_with_a_model_file_passes_validation(self):
        with tempfile.NamedTemporaryFile(suffix=".engine") as model:
            parser = _tracker_parser()
            args = parser.parse_args(["--use_slam", "true", "--loop_closure_mode", "vpr", "--use_vpr", "true",
                                      "--vpr_model_path", model.name])

            cli.validate_loop_closure_arguments(parser, args)  # parser.error() would raise SystemExit

    def test_a_profile_or_set_can_turn_place_recognition_on(self):
        parser = _tracker_parser()
        args = parser.parse_args(["--use_slam", "true", "--loop_closure_mode", "vpr",
                                  "--set", "slam.vpr_options.enabled=true"])

        cli.validate_loop_closure_arguments(parser, args)  # parser.error() would raise SystemExit

    def test_loop_closure_flags_without_slam_fail_before_tracking(self):
        for flags in (["--loop_closure_mode", "vpr", "--use_vpr", "true"], ["--use_vpr", "true"]):
            with self.subTest(flags=flags):
                error = self._main_usage_error(["--dataset", "seq", *flags])

                self.assertIn("--use_slam true", error)

    def test_runtime_error_from_tracking_is_a_usage_error(self):
        # Slam raises RuntimeError for a VPR backend it cannot run.
        runner = types.ModuleType("cuvslam_tools.tracker.runner")
        unavailable = "VPR backend AnyLoc is not available: cuVSLAM was built with USE_TENSORRT=OFF."
        runner.track = mock.Mock(side_effect=RuntimeError(unavailable))
        stderr = io.StringIO()
        with tempfile.NamedTemporaryFile(suffix=".engine") as model, \
                mock.patch.dict(sys.modules, {"cuvslam_tools.tracker.runner": runner}), \
                contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as cm:
                cli.main(["--dataset", "seq", "--use_slam", "true", "--loop_closure_mode", "vpr",
                          "--use_vpr", "true", "--vpr_model_path", model.name])

        self.assertEqual(cm.exception.code, 2)
        self.assertIn(unavailable, stderr.getvalue())
        runner.track.assert_called_once()

    def test_stats_record_the_loop_closures(self):
        stat = mock.Mock(num_loop_closures=3, loop_closure_mode="vpr")

        saved = cli.stat_to_dict(stat)

        self.assertEqual(saved["num_loop_closures"], 3)
        self.assertEqual(saved["loop_closure_mode"], "vpr")

    def test_accepted_odometry_modes_match_the_dataset_registry(self):
        # run_eval.sh passes registry argument tuples straight to this parser, so a
        # mode the registry allows and the parser rejects fails only in CI.
        from cuvslam_tools import dataset_registry

        parser = argparse.ArgumentParser()
        cli.add_tracker_arguments(parser)
        choices = parser._option_string_actions["--odometry_mode"].choices

        self.assertEqual(set(choices), set(dataset_registry.ODOMETRY_MODES))

    def test_help_params_lists_the_parameters_without_the_required_options(self):
        # The reporter requires --test_config, which --help-params must not need, as --help does not.
        vslam = types.ModuleType("cuvslam")
        vslam.param_help = mock.Mock(return_value="odometry.sof.num_desired_tracks (int)")
        parser = argparse.ArgumentParser(prog="cuvslam_reporter")
        parser.add_argument("--test_config", required=True)
        cli.add_tracker_arguments(parser)
        stdout = io.StringIO()
        with mock.patch.dict(sys.modules, {"cuvslam": vslam}), contextlib.redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as cm:
                parser.parse_args(["--help-params", "odometry.sof"])

        self.assertEqual(cm.exception.code, 0)
        vslam.param_help.assert_called_once_with("odometry.sof")
        self.assertIn("odometry.sof.num_desired_tracks", stdout.getvalue())


class TestTrackerParams(unittest.TestCase):
    def test_flags_set_the_odometry_parameters_of_the_same_name(self):
        args = _tracker_parser().parse_args(["--use_gpu", "false", "--multicam_mode", "moderate",
                                             "--rectified_stereo_camera", "true", "--max_frame_delta_s", "0.2"])

        async_sba, params = cli.tracker_params(args)

        self.assertFalse(async_sba)
        self.assertEqual(params["odometry.odometry_mode"], "multicamera")
        self.assertEqual(params["odometry.sof.multicam_mode"], "moderate")
        self.assertFalse(params["odometry.use_gpu"])
        self.assertTrue(params["odometry.sof.rectified_stereo_camera"])
        self.assertEqual(params["odometry.max_frame_delta_s"], 0.2)
        self.assertFalse(params["odometry.enable_observations_export"])
        # The tracker mode sets them; odometry-only runs get no SLAM parameters.
        self.assertNotIn("odometry.sba.async", params)
        self.assertFalse([key for key in params if key.startswith("slam.")])

    def test_files_and_set_win_over_the_flags(self):
        args = _tracker_parser().parse_args(["--use_gpu", "true", "--async_sba", "false"])

        async_sba, params = cli.tracker_params(args, {"odometry.use_gpu": False, "odometry.sba.async": True,
                                                      "odometry.sof.num_desired_tracks": 600})

        self.assertTrue(async_sba, "odometry.sba.async picks the realtime mode")
        self.assertFalse(params["odometry.use_gpu"])
        self.assertEqual(params["odometry.sof.num_desired_tracks"], 600)
        self.assertNotIn("odometry.sba.async", params)

    def test_slam_flags_set_the_slam_parameters(self):
        with tempfile.NamedTemporaryFile(suffix=".engine") as model:
            args = _tracker_parser().parse_args([
                "--use_slam", "true", "--use_gpu", "false", "--loop_closure_mode", "VPR", "--use_vpr", "true",
                "--vpr_model_path", model.name, "--max_map_size", "0", "--visualize_rerun"])

        async_sba, params = cli.tracker_params(args)

        self.assertFalse(async_sba)
        self.assertFalse(params["slam.use_gpu"], "SLAM follows --use_gpu")
        self.assertEqual(params["slam.loop_closure_solver_type"], "vpr")
        self.assertTrue(params["slam.vpr_options.enabled"])
        self.assertEqual(params["slam.vpr_options.model_path"], model.name)
        self.assertEqual(params["slam.max_pose_graph_nodes"], 0)
        self.assertTrue(params["slam.enable_reading_internals"])
        self.assertNotIn("slam.reproduce_mode", params)

    def test_slam_default_map_size_is_left_to_slam(self):
        args = _tracker_parser().parse_args(["--use_slam", "true"])

        self.assertNotIn("slam.max_pose_graph_nodes", cli.tracker_params(args)[1])

    def test_sync_slam_has_to_be_the_opposite_of_async_sba(self):
        for flags, file_params in ((["--async_sba", "true"], {}),
                                   (["--async_sba", "false", "--sync_slam", "false"], {}),
                                   ([], {"odometry.sba.async": True})):
            with self.subTest(flags=flags, file_params=file_params):
                args = _tracker_parser().parse_args(["--use_slam", "true", *flags])

                with self.assertRaisesRegex(ValueError, "opposite"):
                    cli.tracker_params(args, file_params)

        args = _tracker_parser().parse_args(["--use_slam", "true"])
        self.assertTrue(cli.tracker_params(args, {"odometry.sba.async": True, "slam.reproduce_mode": False})[0])
        # Without SLAM, --sync_slam does not matter.
        self.assertTrue(cli.tracker_params(_tracker_parser().parse_args(["--async_sba", "true"]))[0])

    def test_rgbd_takes_the_depth_camera_of_stereo_edex(self):
        args = _tracker_parser().parse_args(["--odometry_mode", "rgbd"])
        with self.assertRaisesRegex(ValueError, "depth_camera_id"):
            cli.tracker_params(args)

        args.depth_camera_id = 1
        args.depth_scale_factor = 5000.0
        params = cli.tracker_params(args)[1]

        self.assertEqual(params["odometry.rgbd_settings.depth_camera_id"], 1)
        self.assertEqual(params["odometry.rgbd_settings.depth_scale_factor"], 5000.0)
        self.assertFalse(params["odometry.rgbd_settings.enable_depth_stereo_tracking"])
        self.assertFalse([key for key in params if key.startswith("odometry.multisensor_settings.")])

    def test_a_mode_set_in_the_files_picks_the_depth_parameters(self):
        args = _tracker_parser().parse_args([])
        args.depth_camera_ids = (0, 2)

        params = cli.tracker_params(args, {"odometry.odometry_mode": "multisensor"})[1]

        self.assertEqual(params["odometry.odometry_mode"], "multisensor")
        self.assertEqual(params["odometry.multisensor_settings.depth_camera_ids"], [0, 2])
        self.assertEqual(params["odometry.multisensor_settings.depth_scale_factor"], 1.0)
        self.assertNotIn("odometry.multisensor_settings.enable_depth_stereo_tracking", params,
                         "Multisensor keeps its default of True")


if __name__ == "__main__":
    unittest.main()
