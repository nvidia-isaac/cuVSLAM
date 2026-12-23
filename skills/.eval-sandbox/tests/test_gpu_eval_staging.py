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

"""Test fixture staging and baseline isolation without a GPU or network."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import yaml

_spec = importlib.util.spec_from_file_location(
    "gpu_staging", Path(__file__).resolve().parents[1] / "prepare_gpu_eval.py")
staging = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(staging)


class GpuStagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "recording"
        self.repo = self.root / "repo"
        (self.repo / "examples/euroc").mkdir(parents=True)
        (self.repo / "tools/python_tools").mkdir(parents=True)
        (self.repo / "VERSION").write_text("17.0.0\n")
        (self.repo / "examples/euroc/dataset_utils.py").write_text("# product helper\n")
        for camera in ("cam0", "cam1"):
            directory = self.dataset / "mav0" / camera
            (directory / "data").mkdir(parents=True)
            (directory / "sensor.yaml").write_bytes(b"original calibration\n")
            (directory / "data.csv").write_bytes(b"# timestamp,filename\r\n1,1.png\r\n2,2.png\r\n3,3.png\r\n")
            for number in (1, 2, 3):
                # Bytes test copying only; these are never used for a replay.
                (directory / "data" / f"{number}.png").write_bytes(f"{camera}:{number}".encode())
        self.output = self.root / "staged/cuvslam-trajectory"

    def stage(self, **overrides):
        kwargs = dict(frames=2, start_frame=1, runtime_python="/opt/runtime/bin/python",
                      templates={"claude-code": "test-template-not-deployed"},
                      skill="cuvslam-trajectory", sequence_name="unit fixture")
        kwargs.update(overrides)
        return staging.stage(self.dataset, self.repo, self.output, **kwargs)

    def test_selected_bytes_hashes_and_baseline_are_preserved(self):
        before = {str(p): p.read_bytes() for p in self.dataset.rglob("*") if p.is_file()}
        manifest = self.stage()
        fixture = self.output / "evals/files/euroc-gpu"
        self.assertEqual(manifest["frames"], 2)
        self.assertEqual(manifest["first_timestamp_ns"], 2)
        for name, digest in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((fixture / name).read_bytes()).hexdigest(), digest)
        self.assertEqual((fixture / "mav0/cam0/data.csv").read_bytes(), b"# timestamp,filename\r\n2,2.png\r\n3,3.png\r\n")
        self.assertFalse((fixture / "mav0/cam0/data/1.png").exists())
        self.assertFalse(list((self.output / "evals/files/cuvslam-repo").rglob("SKILL.md")))
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.dataset.rglob("*") if p.is_file()})
        cases = json.loads((self.output / "evals/evals.json").read_text())["evals"]
        self.assertEqual(cases[-1]["id"], "trajectory-replay-euroc-gpu")
        self.assertTrue(any(c["expected_skill"] is None for c in cases))
        for case in cases:
            for file in case["files"]:
                self.assertTrue((self.output / "evals" / file).exists())

    def test_missing_images_fail_before_creating_output(self):
        (self.dataset / "mav0/cam1/data/3.png").unlink()
        with self.assertRaisesRegex(ValueError, "missing camera image"):
            self.stage()
        self.assertFalse(self.output.exists())

    def test_insufficient_overlap_and_duplicate_timestamps_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "synchronized frames"):
            self.stage(frames=4)
        self.assertFalse(self.output.exists())
        path = self.dataset / "mav0/cam1/data.csv"
        path.write_text("1,1.png\n1,2.png\n")
        with self.assertRaisesRegex(ValueError, "duplicate camera timestamp"):
            self.stage()
        self.assertFalse(self.output.exists())

    def test_existing_output_is_never_overwritten(self):
        self.output.mkdir(parents=True)
        sentinel = self.output / "keep"
        sentinel.write_text("unchanged")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.stage()
        self.assertEqual(sentinel.read_text(), "unchanged")

    def test_output_cannot_recurse_into_product_examples(self):
        self.output = self.repo / "examples/staged-eval"
        with self.assertRaisesRegex(ValueError, "outside.*product checkout"):
            self.stage()
        self.assertFalse(self.output.exists())

    def test_wheel_is_hashed_and_image_recipe_is_inactive(self):
        wheel = self.root / "test.whl"
        wheel.write_bytes(b"test wheel bytes; not installed")
        self.stage(wheel=wheel)
        runtime = json.loads((self.output / "evals/files/gpu-runtime.json").read_text())
        self.assertEqual(runtime["wheel_sha256"], hashlib.sha256(wheel.read_bytes()).hexdigest())
        self.assertTrue((self.output / "evals/.reference/image/Dockerfile").is_file())
        self.assertFalse((self.output / "evals/environment/Dockerfile").exists())

    def test_all_skills_share_templates_and_image_inputs_without_dataset(self):
        templates = {"claude-code": "shared-claude", "codex": "shared-codex"}
        wheel = self.root / "test.whl"
        wheel.write_bytes(b"shared runtime wheel; not installed")
        configs = []
        images = []
        for skill in staging.SKILL_NAMES:
            with self.subTest(skill=skill):
                output = self.root / "shared" / skill
                staging.stage(None, self.repo, output, skill=skill,
                              runtime_python="/opt/shared/bin/python", templates=templates, wheel=wheel)
                config = yaml.safe_load((output / "evals/config.yml").read_text())
                self.assertEqual(config["harbor"]["sandbox"]["templates"], templates)
                self.assertEqual(config["harbor"]["n_concurrent"], 1)
                configs.append(config)
                original = json.loads((staging.SKILLS_ROOT / skill / "evals/evals.json").read_text())
                self.assertEqual(json.loads((output / "evals/evals.json").read_text()), original)
                self.assertFalse((output / "evals/files/euroc-gpu").exists())
                self.assertTrue((output / "SKILL.md").read_text().startswith("---\nname: " + skill))
                self.assertFalse(list((output / "evals/files/cuvslam-repo").rglob("SKILL.md")))
                # Only product/wheel inputs and the common Dockerfile enter the
                # runtime image; each skill's instructions and fixtures stay out.
                paths = [output / "evals/files/cuvslam-repo", output / "evals/.reference/image"]
                images.append({str(p.relative_to(output / "evals")): p.read_bytes()
                               for path in paths for p in path.rglob("*") if p.is_file()})
        self.assertEqual(configs[0], configs[1])
        self.assertEqual(configs[1], configs[2])
        self.assertEqual(images[0], images[1])
        self.assertEqual(images[1], images[2])

    def test_other_skills_can_stage_euroc_without_inheriting_trajectory_case(self):
        for skill in ("cuvslam-onboard", "cuvslam-troubleshoot"):
            with self.subTest(skill=skill):
                output = self.root / "with-data" / skill
                staging.stage(self.dataset, self.repo, output, skill=skill, frames=2,
                              runtime_python="/opt/shared/bin/python",
                              templates={"codex": "shared-codex"})
                self.assertTrue((output / "evals/files/euroc-gpu/fixture-manifest.json").is_file())
                cases = json.loads((output / "evals/evals.json").read_text())["evals"]
                self.assertNotIn("trajectory-replay-euroc-gpu", [case["id"] for case in cases])


if __name__ == "__main__":
    unittest.main()
