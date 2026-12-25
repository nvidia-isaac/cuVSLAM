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

import ctypes.util
import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import uv

# Unit tests must not require the external Rerun Viewer, even in USE_RERUN builds.
os.environ.setdefault("RERUN", "0")

import cuvslam as vslam
import data_gen as data

W, H = 640, 480         # Image size of tracked images
BASELINE = 0.25         # Baseline distance between cameras (m)
STEPS = 30              # Number of tracked frames
FRAME_PERIOD_NS = 1_000_000
NO_MATCH = "No mapped place matched."  # error of a place recognition query that matched nothing

# Real loop-closing imagery for the KITTI-07 tests, which skip without it.
KITTI_07_DIR = os.environ.get("CUVSLAM_KITTI_07_DIR") or os.path.join(
    os.environ.get("CUVSLAM_DATASETS", ""), "kitti", "07"
)

# AnyLoc TensorRT engine of a USE_TENSORRT build; cuvslam_vars.sh exports its path.
ANYLOC_ENGINE = os.environ.get("CUVSLAM_ANYLOC_ENGINE", "")
needs_anyloc = unittest.skipUnless(
    os.path.isfile(ANYLOC_ENGINE), "needs the AnyLoc engine in CUVSLAM_ANYLOC_ENGINE")
needs_cuda = unittest.skipUnless(vslam.is_cuda_build(), "slam.vpr_options.enabled needs slam.use_gpu, which needs a CUDA build")
PACKAGED_ANYLOC = os.path.join(os.path.dirname(vslam.__file__), "anyloc")
PACKAGED_BUILDER = os.path.join(PACKAGED_ANYLOC, "anyloc_engine_builder")
# cuvslam loads the TensorRT of the tensorrt extra by its path, the system's by name
TENSORRT_WHEEL = importlib.util.find_spec("tensorrt_libs") is not None
needs_tensorrt = unittest.skipUnless(TENSORRT_WHEEL or ctypes.util.find_library("nvinfer"), "needs TensorRT")

def make_rig():
    cameras = data.generate_stereo_camera(W, H, BASELINE)
    return vslam.Rig(cameras, [vslam.ImuCalibration()]), cameras

def make_params(use_vpr):
    params = {
        "odometry.odometry_mode": "multicamera",
        "odometry.sof.rectified_stereo_camera": True,
        # Lets the tests read back the pose graph node a match names.
        "slam.enable_reading_internals": True,
        "slam.vpr_options.enabled": use_vpr,
    }
    if use_vpr:
        params["slam.vpr_options.model_path"] = ANYLOC_ENGINE
    return params

def make_tracker(rig, params):
    """An offline tracker, so its SLAM runs with slam.reproduce_mode."""
    return vslam.Tracker(rig, vslam.Tracker.Mode.OdometryWithSlamOffline, params)

def make_slam(rig, primary_cameras, params):
    """A standalone Slam with slam.reproduce_mode, as an offline tracker's."""
    return vslam.Slam(rig, primary_cameras, {**params, "slam.reproduce_mode": True})

def default_param(key):
    return vslam.param_schema()[key]["default"]

def noise_images(seed):
    """Stereo pair of untrackable noise, used where only the pixels matter."""
    rng = np.random.RandomState(seed)
    return [np.ascontiguousarray(rng.randint(0, 256, (H, W), dtype=np.uint8)) for _ in range(2)]

def finished(request):
    """The request, which slam.reproduce_mode must have finished by the time the call that made it returns."""
    if not request.done():
        raise AssertionError("slam.reproduce_mode must finish the request before the call returns")
    return request

def recognize_place(slam, images, timestamp_ns):
    """Return the (result, error_message) of a place recognition query; needs slam.reproduce_mode."""
    request = finished(slam.recognize_place_by_frame(images, timestamp_ns))
    return request.result(), request.error_message

def recognize_match(slam, images, timestamp_ns):
    """Return the matched place, or None when no mapped place matched; fail on any other error."""
    place, error = recognize_place(slam, images, timestamp_ns)
    if place is None and error != NO_MATCH:
        raise AssertionError(f"place recognition failed: {error}")
    return place

def localization_settings(**kwargs):
    """Localization settings with the small probe grid the synthetic map needs."""
    return vslam.Slam.LocalizationSettings(
        horizontal_search_radius=0.25, vertical_search_radius=0.25,
        horizontal_step=0.0625, vertical_step=0.0625, angular_step_rads=0.03125, **kwargs)

def localize_in_map(slam, folder, images, timestamp_ns, settings, guess_pose=None):
    """Localize and return the (pose, error_message) of the request; needs slam.reproduce_mode."""
    request = finished(slam.localize_in_map(folder, timestamp_ns, guess_pose, images, settings))
    return request.result(), request.error_message

def save_map(slam, folder):
    """Save the map and return whether it was saved; needs slam.reproduce_mode."""
    return finished(slam.save_map(folder)).result()

def pose_arrays(pose):
    """Translation and rotation of a Pose as numpy arrays."""
    return np.array(pose.translation, dtype=np.float64), np.array(pose.rotation, dtype=np.float64)


class TestVprBindings(unittest.TestCase):
    """The place recognition API surface, without a tracker."""

    def test_vpr_defaults(self):
        params = vslam.Slam(make_rig()[0], [0, 1]).get_params()
        self.assertFalse(params["slam.vpr_options.enabled"])
        self.assertEqual(params["slam.vpr_options.model_path"], "")
        self.assertAlmostEqual(params["slam.vpr_options.score_threshold"], 0.68, places=5)
        self.assertEqual(params["slam.vpr_options.vocabulary_path"], "")
        self.assertEqual(params["slam.vpr_options.min_training_keyframes"], 10)
        self.assertEqual(params["slam.vpr_options.max_training_keyframes"], 100)
        self.assertEqual(params["slam.loop_closure_solver_type"], "two_steps_easy")
        self.assertEqual(localization_settings().vpr_candidates, 5)

    def test_place_recognition_fields(self):
        place = vslam.Slam.PlaceRecognition()
        place.node_id = 7
        place.pose = vslam.Pose(translation=[1.0, 2.0, 3.0], rotation=[0.0, 0.0, 0.0, 1.0])
        place.score = 0.875
        place.timestamp_ns = 123456789

        self.assertEqual(place.node_id, 7)
        self.assertEqual(list(place.pose.translation), [1.0, 2.0, 3.0])
        self.assertAlmostEqual(place.score, 0.875, places=5)
        self.assertEqual(place.timestamp_ns, 123456789)
        self.assertIn('score', repr(place))

    def test_localization_settings_round_trip_vpr_candidates(self):
        settings = vslam.Slam.LocalizationSettings(
            horizontal_search_radius=1.0, vertical_search_radius=0.5,
            horizontal_step=0.25, vertical_step=0.25, angular_step_rads=0.1,
            vpr_candidates=7)
        self.assertEqual(settings.vpr_candidates, 7)
        self.assertIn('vpr_candidates=7', repr(settings))

        settings.vpr_candidates = 3
        self.assertEqual(settings.vpr_candidates, 3)


class TestVprOff(unittest.TestCase):
    """use_vpr=False has to leave every place recognition call inert rather than fail."""

    def setUp(self):
        self.rig, _ = make_rig()
        self.images = noise_images(1)
        self.tracker = make_tracker(self.rig, make_params(False))

    def test_recognize_reports_an_error_instead_of_a_result(self):
        result, error = recognize_place(self.tracker.slam, self.images, FRAME_PERIOD_NS)

        # A no-match error would hide the misconfiguration.
        self.assertIsNone(result)
        self.assertIn("vpr_options.enabled", error)

    def test_localize_in_map_without_a_guess_pose_is_rejected(self):
        # A usage error: raises before reading the map, so the folder need not exist.
        with self.assertRaises(ValueError) as caught:
            localize_in_map(self.tracker.slam, "/nonexistent/map", self.images, FRAME_PERIOD_NS,
                            localization_settings())
        self.assertIn("vpr_options.enabled", str(caught.exception))


@needs_anyloc
class TestVprFrameSelection(unittest.TestCase):
    """A frame without a primary camera image is refused, and one matching nothing gets the no-match error."""

    def setUp(self):
        self.rig, _ = make_rig()
        self.images = noise_images(2)
        self.params = make_params(True)

    def test_a_frame_with_no_images_reports_an_error(self):
        slam = make_slam(self.rig, [0, 1], self.params)

        result, error = recognize_place(slam, [], FRAME_PERIOD_NS)

        self.assertIsNone(result)
        self.assertIn("primary camera", error)

    def test_a_frame_from_no_primary_camera_reports_an_error(self):
        # Only primary cameras are mapped; others would yield a misleading no-match error.
        slam = make_slam(self.rig, [1], self.params)

        result, error = recognize_place(slam, self.images[:1], FRAME_PERIOD_NS)

        self.assertIsNone(result)
        self.assertIn("primary camera", error)

    def test_an_empty_map_reports_no_match(self):
        slam = make_slam(self.rig, [0, 1], self.params)

        result, error = recognize_place(slam, self.images, FRAME_PERIOD_NS)

        self.assertIsNone(result)
        self.assertEqual(error, NO_MATCH)


class TestVprLoopClosureModeConfig(unittest.TestCase):
    """slam.loop_closure_solver_type vpr on a synthetic sequence, and the configurations it rejects."""

    def setUp(self):
        self.rig, self.cameras = make_rig()

    def vpr_loop_closure_params(self, use_vpr=True):
        return {**make_params(use_vpr), "slam.loop_closure_solver_type": "vpr"}

    def assert_slam_rejects(self, params, field):
        # Slam, not Tracker, which rejects some of these configurations first.
        with self.assertRaises(ValueError) as caught:
            make_slam(self.rig, [0, 1], params)
        self.assertIn("loop_closure_solver_type", str(caught.exception))
        self.assertIn(field, str(caught.exception))

    def test_needs_a_place_recognition_backend(self):
        self.assert_slam_rejects(self.vpr_loop_closure_params(use_vpr=False), "vpr_options.enabled")

    @needs_cuda
    def test_rejects_gt_align_mode(self):
        self.assert_slam_rejects({**self.vpr_loop_closure_params(), "slam.gt_align_mode": True}, "gt_align_mode")

    @needs_anyloc
    def test_tracks_a_synthetic_sequence(self):
        tracker = make_tracker(self.rig, self.vpr_loop_closure_params())
        generator = data.ImageGenerator(self.cameras, STEPS)

        tracked = 0
        for i in range(STEPS):
            images, _ = generator.generate_zoomed_images(i)
            odom_pose, _ = tracker.track(i * FRAME_PERIOD_NS, images)
            tracked += odom_pose.world_from_rig is not None

        self.assertGreater(tracked, 0, "the synthetic sequence did not track")
        # Every frame is within the recent past that loop closure ignores.
        self.assertEqual(len(tracker.slam.get_loop_closure_poses()), 0)


class TestVprAnyLocConfig(unittest.TestCase):
    """The configurations and settings the AnyLoc backend rejects."""

    def test_needs_the_gpu(self):
        # Checked before loading the engine, so it needs neither the file nor USE_TENSORRT.
        params = {**make_params(True), "slam.use_gpu": False,
                  "slam.vpr_options.model_path": "/nonexistent/anyloc.engine"}
        with self.assertRaises(ValueError) as caught:
            make_slam(make_rig()[0], [0, 1], params)
        self.assertIn("use_gpu", str(caught.exception))

    @needs_cuda
    def test_needs_a_score_threshold_in_0_1(self):
        for threshold in (-0.1, 1.5, float("nan")):
            params = {**make_params(True), "slam.vpr_options.score_threshold": threshold,
                      "slam.vpr_options.model_path": "/nonexistent/anyloc.engine"}
            with self.assertRaises(ValueError, msg=threshold) as caught:
                make_slam(make_rig()[0], [0, 1], params)
            self.assertIn("score_threshold", str(caught.exception))

    def test_vocabulary_settings_need_use_vpr(self):
        for name, value in (("vocabulary_path", "/nonexistent/test.vocabulary"),
                            ("min_training_keyframes", 3), ("max_training_keyframes", 200)):
            params = {**make_params(False), f"slam.vpr_options.{name}": value}
            with self.assertRaises(ValueError, msg=name) as caught:
                make_slam(make_rig()[0], [0, 1], params)
            self.assertIn("vpr_options.enabled", str(caught.exception))

    @needs_cuda
    def test_a_vocabulary_file_replaces_the_online_fit_settings(self):
        for name, value in (("min_training_keyframes", 3), ("max_training_keyframes", 200)):
            params = {**make_params(True), "slam.vpr_options.model_path": "/nonexistent/anyloc.engine",
                      "slam.vpr_options.vocabulary_path": "/nonexistent/test.vocabulary",
                      f"slam.vpr_options.{name}": value}
            with self.assertRaises(ValueError, msg=name) as caught:
                make_slam(make_rig()[0], [0, 1], params)
            self.assertIn("vocabulary_path", str(caught.exception))

    @needs_cuda
    def test_online_fit_settings_must_be_in_order(self):
        # 1 <= min <= max.
        for name, value in (("min_training_keyframes", 0), ("max_training_keyframes", 7)):
            params = {**make_params(True), "slam.vpr_options.model_path": "/nonexistent/anyloc.engine",
                      f"slam.vpr_options.{name}": value}
            with self.assertRaises(ValueError, msg=name) as caught:
                make_slam(make_rig()[0], [0, 1], params)
            self.assertIn(name, str(caught.exception))

    def test_vocabulary_builder_needs_its_fit_settings_in_order(self):
        # Checked before loading the engine, as for a session.
        for name, value in (("min_training_keyframes", 0), ("max_training_keyframes", 7)):
            params = {"slam.vpr_options.model_path": "/nonexistent/anyloc.engine", f"slam.vpr_options.{name}": value}
            with self.assertRaises(ValueError, msg=name) as caught:
                vslam.VprVocabularyBuilder(params)
            self.assertIn(name, str(caught.exception))

    def test_vocabulary_builder_needs_an_engine(self):
        with self.assertRaises(RuntimeError):
            vslam.VprVocabularyBuilder({"slam.vpr_options.model_path": "/nonexistent/anyloc.engine"})

    @needs_cuda
    def test_slam_rejects_a_file_that_is_no_engine(self):
        # The error names TensorRT whether TensorRT rejects the file, is missing, as when TestVprWithoutTensorRt
        # runs this, or was not built in
        with tempfile.NamedTemporaryFile() as engine:
            engine.write(b"not an engine")
            engine.flush()
            params = {**make_params(True), "slam.vpr_options.model_path": engine.name}
            with self.assertRaises(RuntimeError) as caught:
                make_slam(make_rig()[0], [0, 1], params)
        self.assertRegex(str(caught.exception), "(?i)tensorrt")

    @needs_anyloc
    def test_localization_without_a_guess_pose_needs_a_candidate(self):
        slam = make_slam(make_rig()[0], [0, 1], make_params(True))
        # Raises before reading the map, so the folder need not exist.
        with self.assertRaises(ValueError) as caught:
            localize_in_map(slam, "/nonexistent/map", noise_images(3), FRAME_PERIOD_NS,
                            localization_settings(vpr_candidates=0))
        self.assertIn("vpr_candidates", str(caught.exception))


@needs_anyloc
class TestVprVocabularyBuilder(unittest.TestCase):
    """A vocabulary file fitted to noise images, and Slam loading it."""

    FILE_BYTES = 24 + 32 * 384 * 4 + 8  # header, 32 centers of 384 floats, no places
    MIN_IMAGES = default_param("slam.vpr_options.min_training_keyframes")

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.path = os.path.join(self.folder, "noise.vocabulary")

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def make_builder(self, max_images=10):
        return vslam.VprVocabularyBuilder({"slam.vpr_options.model_path": ANYLOC_ENGINE,
                                           "slam.vpr_options.max_training_keyframes": max_images})

    @staticmethod
    def add_images(builder, count):
        for seed in range(count):
            builder.add_image(noise_images(seed)[0])

    def vocabulary_params(self):
        return {**make_params(True), "slam.vpr_options.vocabulary_path": self.path}

    def test_capacity_is_max_training_keyframes(self):
        builder = self.make_builder()
        self.assertEqual(builder.capacity, 10)

        self.add_images(builder, 10)
        with self.assertRaises(ValueError):
            builder.add_image(noise_images(10)[0])

    def test_slam_loads_a_saved_vocabulary(self):
        builder = self.make_builder(max_images=self.MIN_IMAGES + 1)
        self.add_images(builder, self.MIN_IMAGES)
        builder.save(self.path)
        self.assertEqual(os.path.getsize(self.path), self.FILE_BYTES)
        # Below capacity, so only the save refuses it.
        with self.assertRaises(ValueError):
            builder.add_image(noise_images(10)[0])

        make_slam(make_rig()[0], [0, 1], self.vocabulary_params())

    def test_save_needs_min_training_keyframes(self):
        builder = vslam.VprVocabularyBuilder({"slam.vpr_options.model_path": ANYLOC_ENGINE,
                                              "slam.vpr_options.min_training_keyframes": 3,
                                              "slam.vpr_options.max_training_keyframes": 10})
        self.add_images(builder, 2)
        with self.assertRaises(ValueError):
            builder.save(self.path)
        self.assertEqual(os.listdir(self.folder), [])

        builder.add_image(noise_images(2)[0])
        builder.save(self.path)
        self.assertEqual(os.path.getsize(self.path), self.FILE_BYTES)

    def test_save_reports_a_path_it_cannot_write(self):
        builder = self.make_builder()
        self.add_images(builder, self.MIN_IMAGES)
        path = os.path.join(self.folder, "missing", "noise.vocabulary")
        with self.assertRaises(RuntimeError) as caught:
            builder.save(path)
        self.assertIn(path, str(caught.exception))

    def test_localize_in_map_reports_a_vocabulary_gone_since_construction(self):
        builder = self.make_builder()
        self.add_images(builder, self.MIN_IMAGES)
        builder.save(self.path)
        slam = make_slam(make_rig()[0], [0, 1], self.vocabulary_params())
        os.remove(self.path)

        # Localizing reads the file again; its error reaches the request instead of escaping.
        pose, error = localize_in_map(slam, self.folder, noise_images(0), 0, localization_settings())
        self.assertIsNone(pose)
        self.assertIn(self.path, error)

    def test_slam_rejects_a_file_that_is_no_vocabulary(self):
        with open(self.path, "wb") as file:
            file.write(b"not a vocabulary")
        with self.assertRaises(RuntimeError) as caught:
            make_slam(make_rig()[0], [0, 1], self.vocabulary_params())
        self.assertIn(self.path, str(caught.exception))


@needs_cuda
@unittest.skipIf(TENSORRT_WHEEL, "cuvslam loads the tensorrt extra's TensorRT by a path the library path can't hide")
class TestVprWithoutTensorRt(unittest.TestCase):
    """Only slam.vpr_options.enabled needs TensorRT: these tests also pass in a process that cannot load it."""

    def run_without_tensorrt(self, *args):
        # An empty libnvinfer first on the library path, which the loader reads only at process start, stands in
        # for a missing one, as in the C++ TensorRtLoaderDeathTest
        with tempfile.TemporaryDirectory() as folder:
            open(os.path.join(folder, "libnvinfer.so.10"), "wb").close()
            path = os.pathsep.join(filter(None, [folder, os.environ.get("LD_LIBRARY_PATH")]))
            return subprocess.run(
                [sys.executable, *args],
                cwd=os.path.dirname(os.path.abspath(__file__)),
                env=dict(os.environ, LD_LIBRARY_PATH=path),
                capture_output=True, text=True, check=False)

    def test_slam_runs_and_use_vpr_names_tensorrt(self):
        hidden = self.run_without_tensorrt("-c", "import ctypes; ctypes.CDLL('libnvinfer.so.10')")
        self.assertNotEqual(hidden.returncode, 0, "the empty libnvinfer did not hide TensorRT")
        module = os.path.splitext(os.path.basename(__file__))[0]  # __name__ is "__main__" when run directly
        result = self.run_without_tensorrt(
            "-m", "unittest", "test_map.TestMap.test_map", f"{module}.TestVprOff",
            f"{module}.TestVprAnyLocConfig.test_slam_rejects_a_file_that_is_no_engine")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(os.path.isfile(PACKAGED_BUILDER), "needs the AnyLoc builder of a TensorRT build")
@needs_tensorrt
class TestBuildAnyLocEngine(unittest.TestCase):
    """Downloads and exports the DINOv2 model, about 300 MB; the wheel check runs it against the installed wheel."""

    def test_the_packaged_builder_makes_an_engine_vpr_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = os.path.join(folder, "anyloc.engine")
            vslam.build_anyloc_engine(engine)
            vslam.VprVocabularyBuilder({"slam.vpr_options.model_path": engine}).add_image(noise_images(0)[0])


class TestBuildAnyLocEngineArguments(unittest.TestCase):
    """What build_anyloc_engine() runs the packaged script with, without running it."""

    def run_script(self, *args):
        with mock.patch("subprocess.run") as run:
            vslam.build_anyloc_engine(*args)
        run.assert_called_once()
        self.assertTrue(run.call_args.kwargs["check"])
        return run.call_args.args[0], run.call_args.kwargs["env"]

    def test_runs_the_packaged_script_with_the_packaged_builder(self):
        command, env = self.run_script(pathlib.Path("/tmp/anyloc.engine"))
        self.assertEqual(command, ["bash", os.path.join(PACKAGED_ANYLOC, "build_anyloc_engine.sh"),
                                   os.path.join(PACKAGED_ANYLOC, "anyloc_engine_builder"),
                                   os.path.join(PACKAGED_ANYLOC, "reference_image.png"), "/tmp/anyloc.engine"])
        self.assertEqual(env["PATH"].split(os.pathsep)[0], os.path.dirname(uv.find_uv_bin()))

    def test_passes_the_work_folder_to_keep(self):
        command, _ = self.run_script("anyloc.engine", pathlib.Path("/data/anyloc"))
        self.assertEqual(command[4:], ["anyloc.engine", "/data/anyloc"])


@unittest.skipUnless(os.path.isdir(KITTI_07_DIR), f"needs real imagery at {KITTI_07_DIR}")
@needs_anyloc
class TestVprAnyLoc(unittest.TestCase):
    """End to end place recognition on KITTI-07; AnyLoc needs 10+ mapped places to answer."""

    # Before the loop: dozens of keyframes, no revisits.
    N_FRAMES = 300
    QUERY_STRIDE = 10
    # No revisits, so a match must be a node mapped about the same time.
    MAX_TIME_TO_NODE_NS = 3_000_000_000

    @classmethod
    def setUpClass(cls):
        try:
            from cuvslam_tools.tracker.edex_reader import EdexReader
        except ImportError as exc:
            raise unittest.SkipTest(f"needs cuvslam_tools to read the sequence: {exc}")
        cls.make_reader = staticmethod(
            lambda: EdexReader(KITTI_07_DIR, stereo_edex=os.path.join(KITTI_07_DIR, "stereo.edex")))
        cls.rig = cls.make_reader().rig
        cls.map_dir = tempfile.mkdtemp()
        cls.vocabulary_dir = tempfile.mkdtemp()
        cls.tracker = cls.make_tracker(cls.anyloc_params())
        cls.tracker.slam.get_pose_graph()  # enables publishing the pose graph
        cls.frames = cls.track_prefix(cls.tracker)
        if not save_map(cls.tracker.slam, cls.map_dir):
            raise RuntimeError(f"could not save the KITTI-07 map to {cls.map_dir}")
        cls.vocabulary_path = os.path.join(cls.vocabulary_dir, "kitti_07.vocabulary")
        cls.fit_vocabulary(cls.vocabulary_path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.map_dir, ignore_errors=True)
        shutil.rmtree(cls.vocabulary_dir, ignore_errors=True)

    @staticmethod
    def anyloc_params():
        return {**make_params(True), "slam.max_pose_graph_nodes": 0}  # never merge nodes out of the VPR map

    @classmethod
    def fit_vocabulary(cls, path):
        """Fit a vocabulary file to images spread over the whole sequence, up to the builder's capacity."""
        builder = vslam.VprVocabularyBuilder({"slam.vpr_options.model_path": ANYLOC_ENGINE})
        reader = cls.make_reader()
        reader.replay(_VocabularyReplay(builder, reader.total_frames // builder.capacity + 1))
        builder.save(path)

    @classmethod
    def make_tracker(cls, params):
        return make_tracker(cls.rig, params)

    @classmethod
    def track_prefix(cls, tracker, n_frames=None):
        """Track the sequence start into the map and return the frames kept to query."""
        replay = _PrefixReplay(tracker, n_frames or cls.N_FRAMES, cls.QUERY_STRIDE)
        try:
            cls.make_reader().replay(replay)
        except _StopReplay:
            pass
        return replay.kept

    def recognize_all(self, slam, frames):
        """Query every kept frame and return the confidently recognized ones."""
        recognized = []
        for timestamp, images in frames:
            place = recognize_match(slam, images, timestamp)
            if place is not None and place.score > 0.9:
                recognized.append((timestamp, place))
        return recognized

    def test_mapped_frames_recognize_themselves(self):
        recognized = self.recognize_all(self.tracker.slam, self.frames)
        self.assertGreater(len(recognized), 0, "the sequence mapped no recognizable place")

        # A match names a node of this session and reports its live pose.
        nodes = {node.id: node.node_pose for node in self.tracker.slam.get_pose_graph().nodes}
        for timestamp, place in recognized:
            self.assertIn(place.node_id, nodes)
            np.testing.assert_allclose(
                np.array(place.pose.translation), np.array(nodes[place.node_id].translation), atol=1e-5)
            self.assertLessEqual(place.score, 1.0 + 1e-5)
            self.assertLessEqual(abs(place.timestamp_ns - timestamp), self.MAX_TIME_TO_NODE_NS)

    def test_a_session_fits_its_own_vocabulary_at_min_training_keyframes(self):
        # Fewer keyframes than the default minimum: only a minimum of 1 has a vocabulary to recognize with.
        default = default_param("slam.vpr_options.min_training_keyframes")
        for min_keyframes, recognized in ((1, True), (default, False)):
            params = {**self.anyloc_params(), "slam.vpr_options.min_training_keyframes": min_keyframes}
            tracker = self.make_tracker(params)
            tracker.slam.get_pose_graph()  # enables publishing the pose graph
            timestamp, images = self.track_prefix(tracker, n_frames=10)[0]
            self.assertLess(len(tracker.slam.get_pose_graph().nodes), default)
            place = recognize_match(tracker.slam, images, timestamp)
            self.assertEqual(place is not None, recognized, msg=min_keyframes)

    def test_unrelated_image_is_not_recognized(self):
        timestamp, images = self.frames[-1]
        rng = np.random.RandomState(99)
        noise = [np.ascontiguousarray(rng.randint(0, 256, image.shape).astype(image.dtype)) for image in images]

        place = recognize_match(self.tracker.slam, noise, timestamp + 1)
        if place is not None:
            self.assertLess(place.score, 0.9, "an unrelated image was recognized")

    def test_a_new_session_gets_the_places_by_localizing_in_the_saved_map(self):
        # One LMDB database holds both maps, so localizing in it brings the places along.
        self.assertEqual(os.listdir(self.map_dir), ["data.mdb"])
        mapped = self.recognize_all(self.tracker.slam, self.frames)
        self.assertTrue(mapped)

        session = self.make_tracker(self.anyloc_params())
        localized_at = None
        for timestamp, images in self.frames[::3]:
            session.track(timestamp, images)
            pose, _ = localize_in_map(session.slam, self.map_dir, images, timestamp, localization_settings())
            if pose is not None:
                localized_at = timestamp
                break
        self.assertIsNotNone(localized_at, "no frame relocalized in the saved map")

        # Same node ids and timestamps: the VPR map came with the pose graph its ids refer to.
        images_by_timestamp = dict(self.frames)
        for timestamp, place in mapped:
            if timestamp == localized_at:
                continue  # its own frame was just added to the map again
            reloaded = recognize_match(session.slam, images_by_timestamp[timestamp], timestamp)
            self.assertIsNotNone(reloaded)
            self.assertGreater(reloaded.score, 0.9)
            self.assertEqual(reloaded.node_id, place.node_id)
            self.assertEqual(reloaded.timestamp_ns, place.timestamp_ns)

    def test_an_attached_map_keeps_its_places_when_the_session_ends(self):
        # With map_path the map lives in LMDB; ending the session writes the VPR map there too.
        map_dir = tempfile.mkdtemp()
        try:
            tracker = self.make_tracker({**self.anyloc_params(), "slam.map_path": map_dir})
            frames = self.track_prefix(tracker, n_frames=200)
            del tracker

            results = [self.relocalize(timestamp, images, localization_settings(), map_dir)
                       for timestamp, images in frames[::2]]
            self.assertTrue(any(pose is not None for pose, _ in results),
                            f"nothing relocalized in the attached map; errors were {sorted({e for _, e in results})}")
        finally:
            shutil.rmtree(map_dir, ignore_errors=True)

    def relocalize(self, timestamp, images, settings, folder, params=None):
        """Localize one frame of a fresh session in the saved map, without a guess pose."""
        tracker = self.make_tracker(params or self.anyloc_params())
        tracker.track(timestamp, images)
        return localize_in_map(tracker.slam, folder, images, timestamp, settings)

    def test_localization_without_a_guess_pose_is_seeded_by_the_saved_index(self):
        # Kidnapped robot: the saved index proposes candidates, each verified geometrically.
        settings = localization_settings(vpr_candidates=3)
        results = [self.relocalize(timestamp, images, settings, self.map_dir)
                   for timestamp, images in self.frames[::3]]
        localized = [pose for pose, _ in results if pose is not None]
        self.assertTrue(localized, "no frame of the sequence relocalized without a guess pose; "
                                   f"errors were {sorted({error for _, error in results})}")
        # Failures come from places VPR did not recognize or candidates that did not verify.
        for pose, error in results:
            if pose is None:
                self.assertTrue("did not recognize this place" in error or "Can't localize" in error, error)

    def test_localization_without_a_guess_pose_needs_a_map_that_carries_an_index(self):
        # Saved without place recognition, so it must fail rather than grid-search the whole map.
        tracker = self.make_tracker(make_params(False))
        frames = self.track_prefix(tracker, n_frames=60)
        folder = tempfile.mkdtemp()
        try:
            self.assertTrue(save_map(tracker.slam, folder))
            del tracker

            timestamp, images = frames[0]
            pose, error = self.relocalize(timestamp, images, localization_settings(vpr_candidates=3), folder)

            self.assertIsNone(pose)
            self.assertIn("did not recognize this place", error)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_a_session_of_another_vocabulary_leaves_the_saved_index_unused(self):
        # The saved map fitted its own vocabulary, so only a guess pose localizes in it.
        params = {**self.anyloc_params(), "slam.vpr_options.vocabulary_path": self.vocabulary_path}
        poses = {stamped.timestamp_ns: stamped.pose for stamped in self.tracker.slam.get_all_slam_poses()}

        localized = 0
        for timestamp, images in self.frames[::3]:
            session = self.make_tracker(params)
            session.track(timestamp, images)
            pose, error = localize_in_map(session.slam, self.map_dir, images, timestamp,
                                          localization_settings(vpr_candidates=3))
            self.assertIsNone(pose)
            self.assertIn("did not recognize this place", error)

            pose, _ = localize_in_map(session.slam, self.map_dir, images, timestamp, localization_settings(),
                                      poses[timestamp])
            localized += pose is not None
        self.assertGreater(localized, 0, "no frame localized in the saved map even with a guess pose")

    def test_sessions_that_share_a_vocabulary_file_localize_in_each_others_maps(self):
        params = {**self.anyloc_params(), "slam.vpr_options.vocabulary_path": self.vocabulary_path}
        tracker = self.make_tracker(params)
        frames = self.track_prefix(tracker, n_frames=200)
        folder = tempfile.mkdtemp()
        try:
            self.assertTrue(save_map(tracker.slam, folder))
            del tracker

            results = [self.relocalize(timestamp, images, localization_settings(vpr_candidates=3), folder, params)
                       for timestamp, images in frames[::3]]
            self.assertTrue(any(pose is not None for pose, _ in results),
                            f"no frame relocalized without a guess pose; errors were {sorted({e for _, e in results})}")
        finally:
            shutil.rmtree(folder, ignore_errors=True)


@unittest.skipUnless(os.path.isdir(KITTI_07_DIR), f"needs a loop-closing sequence at {KITTI_07_DIR}")
@needs_anyloc
class TestVprFollowsPoseGraph(unittest.TestCase):
    """A recognized place reports its node's current pose, not the one it was mapped with."""

    # Queried mid-run and again at the end; early, so the late loop closures can move them.
    EARLY_FRAMES = (60, 100, 140, 180)
    # Stride of the frames checked against the final pose graph.
    QUERY_STRIDE = 50
    # Minimum early-node motion for the test to prove anything.
    MIN_DISPLACEMENT_M = 0.01
    # Querying a map with its own sequence is the easiest case, so the bar is high.
    MIN_RECALL = 0.9
    MAX_MATCH_DISTANCE_M = 10.0

    def setUp(self):
        try:
            from cuvslam_tools.tracker.edex_reader import EdexReader
        except ImportError as exc:
            self.skipTest(f"needs cuvslam_tools to read the sequence: {exc}")

        self.reader = EdexReader(KITTI_07_DIR, stereo_edex=os.path.join(KITTI_07_DIR, "stereo.edex"))
        self.assertTrue(self.reader.validate_rig(), f"invalid rig in {KITTI_07_DIR}")

        params = {
            "odometry.odometry_mode": "multicamera",
            "odometry.sof.rectified_stereo_camera": True,
            "odometry.enable_observations_export": True,
            "odometry.enable_landmarks_export": True,
            "slam.enable_reading_internals": True,
            # Unbounded, so early nodes are not merged away before the loop closes.
            "slam.max_pose_graph_nodes": 0,
            "slam.vpr_options.enabled": True,
            "slam.vpr_options.model_path": ANYLOC_ENGINE,
        }
        self.tracker = make_tracker(self.reader.rig, params)
        self.tracker.slam.get_pose_graph()  # enables publishing the pose graph

    def test_recognized_pose_follows_the_optimization(self):
        replay = _VprReplay(self, self.tracker)
        self.reader.replay(replay)
        self.assertGreater(replay.n_frames, 0, f"no frames replayed from {KITTI_07_DIR}")

        loop_closures = self.tracker.slam.get_loop_closure_poses()
        self.assertGreater(len(loop_closures), 0,
                           f"{KITTI_07_DIR} closed no loop, so no optimization moved any node")

        nodes = {node.id: node.node_pose for node in self.tracker.slam.get_pose_graph().nodes}
        self.assertGreater(len(nodes), 0, "pose graph came back empty")

        # (a) Answers carry the named node's live pose, near where the frame was taken.
        n_checked = 0
        far = []
        for frame_id, (timestamp, images, tracked_pose) in sorted(replay.kept_frames.items()):
            place = recognize_match(self.tracker.slam, images, timestamp)
            if place is None:
                continue
            self.assertIn(place.node_id, nodes, "a match named a node the pose graph does not have")
            place_t, place_q = pose_arrays(place.pose)
            node_t, node_q = pose_arrays(nodes[place.node_id])
            np.testing.assert_allclose(place_t, node_t, atol=1e-5)
            self.assertAlmostEqual(abs(float(np.dot(place_q, node_q))), 1.0, places=5)
            distance = float(np.linalg.norm(place_t - pose_arrays(tracked_pose)[0]))
            if distance > self.MAX_MATCH_DISTANCE_M:
                far.append((frame_id, distance))
            n_checked += 1
        self.assertGreater(n_checked, 0, "no frame was recognized, so nothing was checked")

        recall = n_checked / len(replay.kept_frames)
        print(f"place recognition recall over {len(replay.kept_frames)} sampled frames of "
              f"{replay.n_frames}: {recall:.2f}, worst match distance "
              f"{max((d for _, d in far), default=0.0):.2f} m")
        self.assertGreaterEqual(
            recall, self.MIN_RECALL,
            f"only {recall:.2f} of the sampled frames were recognized in a map built from the same "
            f"sequence, below the {self.MIN_RECALL:.2f} this has held at")
        self.assertFalse(far, f"matches further than {self.MAX_MATCH_DISTANCE_M} m from where the "
                              f"frame was taken: {far}")

        # (b) The optimization did move those nodes.
        displacements = {}
        for frame_id, (timestamp, images, first) in sorted(replay.early_results.items()):
            again = recognize_match(self.tracker.slam, images, timestamp)
            if again is None or again.node_id != first.node_id:
                # Matched another node, so the pose difference is meaningless.
                continue
            displacements[frame_id] = float(
                np.linalg.norm(pose_arrays(again.pose)[0] - pose_arrays(first.pose)[0]))

        print(f"\nplace recognition pose displacement over {replay.n_frames} frames and "
              f"{len(loop_closures)} loop closures, per early frame (m): "
              + ", ".join(f"{frame_id}: {value:.4f}" for frame_id, value in displacements.items()))

        self.assertTrue(displacements,
                        "no early frame kept matching the same node, so this run compared nothing; "
                        "the check above is vacuous - pick other early frames or another sequence")
        worst = max(displacements.values())
        self.assertGreater(
            worst, self.MIN_DISPLACEMENT_M,
            f"the optimization moved no early node by more than {worst:.4f} m, so this run does NOT "
            f"show that place recognition follows the pose graph - it would pass unchanged against a "
            f"backend that reported the pose stored when the frame was mapped. Pick an early frame "
            f"or a sequence where the optimization actually moves a node.")


@unittest.skipUnless(os.path.isdir(KITTI_07_DIR), f"needs a loop-closing sequence at {KITTI_07_DIR}")
@needs_anyloc
class TestVprLoopClosureMode(unittest.TestCase):
    """slam.loop_closure_solver_type vpr closes real loops from place recognition candidates."""

    # Loop closures must revisit, in ground truth, a place this close and this old.
    REVISIT_RADIUS_M = 15.0
    REVISIT_MIN_AGE_NS = 20_000_000_000

    def setUp(self):
        try:
            from cuvslam_tools.tracker.edex_reader import EdexReader
        except ImportError as exc:
            self.skipTest(f"needs cuvslam_tools to read the sequence: {exc}")

        self.reader = EdexReader(KITTI_07_DIR, stereo_edex=os.path.join(KITTI_07_DIR, "stereo.edex"))
        self.assertTrue(self.reader.validate_rig(), f"invalid rig in {KITTI_07_DIR}")

        params = {
            "odometry.odometry_mode": "multicamera",
            "odometry.sof.rectified_stereo_camera": True,
            "odometry.enable_observations_export": True,
            "odometry.enable_landmarks_export": True,
            "slam.enable_reading_internals": True,
            "slam.max_pose_graph_nodes": 0,
            "slam.vpr_options.enabled": True,
            "slam.vpr_options.model_path": ANYLOC_ENGINE,
            "slam.loop_closure_solver_type": "vpr",
        }
        self.tracker = make_tracker(self.reader.rig, params)
        self.tracker.slam.get_pose_graph()  # enables publishing the pose graph

    def test_vpr_driven_loop_closure_closes_a_loop(self):
        replay = _VprReplay(self, self.tracker)
        self.reader.replay(replay)
        self.assertGreater(replay.n_frames, 0, f"no frames replayed from {KITTI_07_DIR}")

        loop_closures = self.tracker.slam.get_loop_closure_poses()
        self.assertGreater(
            len(loop_closures), 0,
            f"slam.loop_closure_solver_type=vpr closed no loop on {KITTI_07_DIR}, which two_steps_easy does close")

        # KITTI ground truth has one row per frame, in replay order.
        gt_positions = np.loadtxt(os.path.join(KITTI_07_DIR, "gt.txt")).reshape(-1, 3, 4)[:, :, 3]
        self.assertEqual(len(gt_positions), len(replay.timestamps))
        frame_of = {timestamp: frame for frame, timestamp in enumerate(replay.timestamps)}
        for loop_closure in loop_closures:
            frame = frame_of[loop_closure.timestamp_ns]
            earlier = [f for f, timestamp in enumerate(replay.timestamps)
                       if loop_closure.timestamp_ns - timestamp >= self.REVISIT_MIN_AGE_NS]
            self.assertTrue(earlier, f"loop closure at frame {frame} has no earlier past to be back at")
            distance = np.min(np.linalg.norm(gt_positions[earlier] - gt_positions[frame], axis=1))
            self.assertLess(distance, self.REVISIT_RADIUS_M,
                            f"loop closure at frame {frame} is {distance:.1f} m from anywhere the car had been")


class _VprReplay:
    """EdexReader processor that tracks and maps every frame and keeps a few to query."""

    def __init__(self, test, tracker):
        self.test = test
        self.tracker = tracker
        self.kept_frames = {}     # frame_id -> (timestamp, images, pose), queried after tracking
        self.early_results = {}   # frame_id -> (timestamp, images, place found mid-run)
        self.timestamps = []      # of every frame, in replay order
        self.n_frames = 0

    def process_images(self, frame_id, timestamps, images, masks, depths=None):
        timestamp = max(timestamps)
        self.tracker.track(timestamp, images, masks, depths)
        self.timestamps.append(timestamp)
        self.n_frames += 1

        # The reader reuses its images list, so copy kept frames.
        if frame_id % TestVprFollowsPoseGraph.QUERY_STRIDE == 0:
            self.kept_frames[frame_id] = (timestamp,
                                          [np.array(image, copy=True) for image in images],
                                          self.tracker.slam.get_pose())
        if frame_id in TestVprFollowsPoseGraph.EARLY_FRAMES:
            place = recognize_match(self.tracker.slam, images, timestamp)
            if place is not None:
                self.early_results[frame_id] = (
                    timestamp, [np.array(image, copy=True) for image in images], place)

    def process_imu(self, timestamp, linear_accelerations, angular_velocities):
        """Ignore IMU samples: place recognition is answered from images alone."""

    def get_camera_pose(self, frame_id):
        """Poses come from the pose graph instead."""
        return None

    def set_frame_metadata(self, frame_id, metadata):
        """Ignore replay metadata: the sequence is replayed once, forward."""


class _StopReplay(Exception):
    """Ends EdexReader.replay() early."""


class _PrefixReplay:
    """EdexReader processor that maps the first n_frames and keeps every stride-th."""

    def __init__(self, tracker, n_frames, stride):
        self.tracker = tracker
        self.n_frames = n_frames
        self.stride = stride
        self.kept = []  # (timestamp, images) to query with
        self.n_tracked = 0

    def process_images(self, frame_id, timestamps, images, masks, depths=None):
        if self.n_tracked == self.n_frames:
            raise _StopReplay()
        timestamp = max(timestamps)
        self.tracker.track(timestamp, images, masks, depths)
        # The reader reuses its images list, so copy kept frames.
        if self.n_tracked % self.stride == 0:
            self.kept.append((timestamp, [np.array(image, copy=True) for image in images]))
        self.n_tracked += 1

    def process_imu(self, timestamp, linear_accelerations, angular_velocities):
        """Ignore IMU samples: place recognition is answered from images alone."""

    def get_camera_pose(self, frame_id):
        """Poses come from the pose graph instead."""
        return None

    def set_frame_metadata(self, frame_id, metadata):
        """Ignore replay metadata: the sequence is replayed once, forward."""


class _VocabularyReplay:
    """EdexReader processor that adds the first camera's image of every stride-th frame to a vocabulary builder."""

    def __init__(self, builder, stride):
        self.builder = builder
        self.stride = stride
        self.n_frames = 0

    def process_images(self, frame_id, timestamps, images, masks, depths=None):
        if self.n_frames % self.stride == 0:
            self.builder.add_image(images[0])
        self.n_frames += 1

    def process_imu(self, timestamp, linear_accelerations, angular_velocities):
        """Ignore IMU samples: the vocabulary is fitted to images alone."""

    def get_camera_pose(self, frame_id):
        """Nothing is tracked."""
        return None

    def set_frame_metadata(self, frame_id, metadata):
        """Ignore replay metadata: the sequence is replayed once, forward."""


if __name__ == "__main__":
    unittest.main()
