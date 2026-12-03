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

"""build_anyloc_engine.py tests; standard library only, with the downloads and every command it runs faked."""

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_anyloc_engine as script  # noqa: E402

SOURCE_URL = "https://example.com/dinov2.tar.gz"
CHECKPOINT_URL = "https://example.com/dinov2_vits14_pretrain.pth"
CHECKPOINT = b"DINOv2 ViT-S/14 weights"
PYTHON = "/usr/bin/python3.12"


def make_tarball() -> bytes:
    """A GitHub archive of the DINOv2 source: one folder, with the dinov2 package in it."""
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        content = b"# dinov2\n"
        member = tarfile.TarInfo("dinov2-7764ea0/dinov2/__init__.py")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    return stream.getvalue()


TARBALL = make_tarball()


class TestBuildAnyLocEngine(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.package = self.folder / "package"
        (self.package / "anyloc_export").mkdir(parents=True)
        (self.package / "requirements.txt").write_text("torch\n")
        (self.package / "reference_image.png").write_bytes(b"png")
        (self.package / "export_pins.json").write_text(json.dumps({
            "layer": 9,
            "size": 322,
            "dinov2_source": {"url": SOURCE_URL, "sha256": hashlib.sha256(TARBALL).hexdigest()},
            "dinov2_checkpoint": {"url": CHECKPOINT_URL, "sha256": hashlib.sha256(CHECKPOINT).hexdigest()},
        }))
        self.builder = self.package / "anyloc_engine_builder"
        self.builder.touch(mode=0o755)
        (self.folder / "out").mkdir()
        self.engine = self.folder / "out" / "anyloc.engine"
        self.temporary = self.folder / "tmp"
        self.temporary.mkdir()

        self.served = {SOURCE_URL: TARBALL, CHECKPOINT_URL: CHECKPOINT}
        self.offline = set()
        self.downloads = []
        self.commands = []
        self.export = None
        self.builder_saw = None
        self.builder_fails = False
        for patch in (mock.patch.object(script, "HERE", self.package),
                      mock.patch.object(script.tempfile, "tempdir", str(self.temporary)),
                      mock.patch.object(script.urllib.request, "urlopen", self.urlopen),
                      mock.patch.object(script.subprocess, "run", self.run_command),
                      mock.patch.object(script.time, "sleep")):
            patch.start()
            self.addCleanup(patch.stop)

    def urlopen(self, url, timeout):
        self.downloads.append(url)
        if url in self.offline:
            raise urllib.error.URLError("network is unreachable")
        return io.BytesIO(self.served[url])

    def run_command(self, command, check, **kwargs):
        self.commands.append(command)
        if command[1:] == ["-c", "import sys; print(*sys.version_info[:2])"]:
            return subprocess.CompletedProcess(command, 0, stdout="3 12\n")
        if command[1:3] == ["-m", "venv"]:
            (Path(command[3]) / "bin").mkdir(parents=True)
        elif command[1:3] == ["-m", "anyloc_export.export_dinov2_onnx"]:
            options = dict(zip(command[3::2], command[4::2]))
            self.export = {"command": command, "options": options, "env": kwargs["env"],
                           "source_tree": (Path(options["--dinov2_src"]) / "dinov2" / "__init__.py").is_file(),
                           "checkpoint": Path(options["--checkpoint"]).read_bytes()}
            for flag in ("--output", "--reference_input", "--reference_output"):
                Path(options[flag]).write_bytes(b"written by the export")
        elif command[0] == str(self.builder):
            flags = dict(argument.split("=", 1) for argument in command[1:])
            self.builder_saw = {flag: Path(path).is_file() for flag, path in flags.items() if flag != "--engine"}
            if self.builder_fails:
                raise subprocess.CalledProcessError(1, command)
            Path(flags["--engine"]).write_bytes(b"engine")
        return subprocess.CompletedProcess(command, 0)

    def main(self, *options, engine=None, builder=None):
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            code = script.main(["--engine", str(engine or self.engine), "--builder", builder or str(self.builder),
                                "--python", PYTHON, *options])
        self.stderr = stderr.getvalue()
        return code

    def test_keeps_only_the_engine(self):
        self.assertEqual(self.main(), 0)
        self.assertEqual(self.engine.read_bytes(), b"engine")
        # The builder checked the engine against the arrays the export wrote, which then went with the rest.
        self.assertEqual(self.builder_saw, {"--onnx": True, "--reference_input": True, "--reference_output": True})
        self.assertEqual(list(self.temporary.iterdir()), [])
        self.assertEqual([path.name for path in self.engine.parent.iterdir()], ["anyloc.engine"])

    def test_exports_the_pinned_model_in_a_venv_of_the_requirements(self):
        self.assertEqual(self.main(), 0)
        self.assertEqual(self.downloads, [SOURCE_URL, CHECKPOINT_URL])
        options = self.export["options"]
        self.assertEqual((options["--layer"], options["--size"]), ("9", "322"))
        self.assertEqual(options["--reference_image"], str(self.package / "reference_image.png"))
        self.assertTrue(self.export["source_tree"])
        self.assertEqual(self.export["checkpoint"], CHECKPOINT)
        self.assertEqual(self.export["env"]["PYTHONPATH"], str(self.package))

        venv = next(Path(command[3]) for command in self.commands if command[:3] == [PYTHON, "-m", "venv"])
        python = str(venv / "bin" / "python")
        self.assertIn([python, "-m", "pip", "install", "--disable-pip-version-check", "-r",
                       str(self.package / "requirements.txt")], self.commands)
        self.assertEqual(self.export["command"][0], python)

    def test_refuses_a_download_with_another_sha256(self):
        self.served[CHECKPOINT_URL] = b"other weights"
        self.assertEqual(self.main(), 1)
        self.assertIn("SHA256", self.stderr)
        self.assertIsNone(self.export)
        self.assertFalse(self.engine.exists())
        self.assertEqual(list(self.temporary.iterdir()), [])

    def test_checks_a_local_copy_before_downloading_anything(self):
        checkpoint = self.folder / "dinov2_vits14_pretrain.pth"
        checkpoint.write_bytes(b"other weights")
        self.assertEqual(self.main("--checkpoint", str(checkpoint)), 1)
        self.assertIn(str(checkpoint), self.stderr)
        self.assertEqual(self.downloads, [])

    def test_builds_from_local_copies_without_network_access(self):
        self.offline = {SOURCE_URL, CHECKPOINT_URL}
        checkpoint = self.folder / "dinov2_vits14_pretrain.pth"
        checkpoint.write_bytes(CHECKPOINT)
        tarball = self.folder / "dinov2.tar.gz"
        tarball.write_bytes(TARBALL)
        self.assertEqual(self.main("--checkpoint", str(checkpoint), "--dinov2_source", str(tarball)), 0)
        self.assertEqual(self.downloads, [])
        self.assertEqual(self.export["options"]["--checkpoint"], str(checkpoint))
        self.assertTrue(self.export["source_tree"])
        # The user's copies stay; only what the script made goes.
        self.assertTrue(checkpoint.is_file() and tarball.is_file())

    def test_takes_an_extracted_source_tree_as_it_is(self):
        tree = self.folder / "dinov2-src"
        (tree / "dinov2").mkdir(parents=True)
        (tree / "dinov2" / "__init__.py").touch()
        self.assertEqual(self.main("--dinov2_source", str(tree)), 0)
        self.assertEqual(self.export["options"]["--dinov2_src"], str(tree))
        self.assertEqual(self.downloads, [CHECKPOINT_URL])

    def test_runs_a_builder_given_relative_to_the_working_folder(self):
        previous = os.getcwd()
        os.chdir(self.package)
        self.addCleanup(os.chdir, previous)
        self.assertEqual(self.main(builder="./anyloc_engine_builder"), 0)
        self.assertIsNotNone(self.builder_saw)
        self.assertEqual(self.engine.read_bytes(), b"engine")

    def test_a_failed_build_leaves_nothing_behind(self):
        self.builder_fails = True
        self.assertEqual(self.main(), 1)
        self.assertIn("anyloc_engine_builder", self.stderr)
        self.assertFalse(self.engine.exists())
        self.assertEqual(list(self.temporary.iterdir()), [])

    def test_says_what_to_do_without_network_access(self):
        self.offline = {SOURCE_URL}
        self.assertEqual(self.main(), 1)
        self.assertEqual(self.downloads, [SOURCE_URL] * script.DOWNLOAD_ATTEMPTS)
        self.assertIn("local copy", self.stderr)

    def test_needs_the_folder_it_writes_the_engine_to(self):
        self.assertEqual(self.main(engine=self.folder / "missing" / "anyloc.engine"), 1)
        self.assertIn("is not a folder", self.stderr)
        self.assertEqual(self.downloads, [])

    def test_needs_the_files_it_ships_with(self):
        (self.package / "export_pins.json").unlink()
        self.assertEqual(self.main(), 1)
        self.assertIn("export_pins.json", self.stderr)
        self.assertEqual(self.downloads, [])


class TestVenvBase(unittest.TestCase):
    def test_makes_the_venv_from_this_python_when_it_can(self):
        self.assertEqual(script.venv_base(None, (3, 12)), sys.executable)

    def test_looks_for_one_it_can_on_path_otherwise(self):
        on_path = {"python3.11": "/usr/bin/python3.11", "python3.10": "/usr/bin/python3.10"}
        with mock.patch.object(script.shutil, "which", on_path.get):
            self.assertEqual(script.venv_base(None, (3, 13)), "/usr/bin/python3.11")

    def test_says_how_to_choose_one_when_path_has_none(self):
        with mock.patch.object(script.shutil, "which", return_value=None):
            with self.assertRaisesRegex(script.BuildError, r"Python 3\.13 .* pass --python"):
                script.venv_base(None, (3, 13))

    def test_refuses_a_python_the_export_cannot_use(self):
        answer = subprocess.CompletedProcess([], 0, stdout="3 13\n")
        with mock.patch.object(script.subprocess, "run", return_value=answer):
            with self.assertRaisesRegex(script.BuildError, r"is Python 3\.13"):
                script.venv_base("/opt/python3.13/bin/python3", (3, 12))


if __name__ == "__main__":
    unittest.main()
