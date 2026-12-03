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

"""Build the AnyLoc TensorRT engine on this machine from the pinned DINOv2 model, keeping only the engine."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

#: The folder the packages ship this script in, with the export code, requirements.txt, export_pins.json and the
#: reference image; the build stages it in anyloc/package.
HERE = Path(__file__).resolve().parent

#: Pythons the export venv can be made from: the pinned numpy has wheels for these only.
EXPORT_PYTHONS = ((3, 10), (3, 11), (3, 12))

DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_TIMEOUT_S = 60


class BuildError(Exception):
    """Why the engine was not built, for the user."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Downloads the pinned DINOv2 source and checkpoint, exports the AnyLoc model and its reference arrays "
               "in a temporary venv of requirements.txt, and builds the engine with anyloc_engine_builder, which "
               "checks it against those arrays. Everything but the engine is deleted.")
    parser.add_argument("--engine", type=Path, required=True, help="where to write the engine")
    parser.add_argument("--builder", type=Path, required=True, help="the anyloc_engine_builder to build it with")
    parser.add_argument("--python",
                        help="Python 3.10 to 3.12 to make the venv from (default: this one, or the newest "
                             "python3.1x on PATH)")
    parser.add_argument("--checkpoint", type=Path,
                        help="local copy of dinov2_vits14_pretrain.pth, instead of downloading it")
    parser.add_argument("--dinov2_source", type=Path,
                        help="local copy of the pinned DINOv2 source, its GitHub tarball or the extracted tree, "
                             "instead of downloading it")
    return parser


def check_pinned(path: Path, pin: dict, what: str) -> Path:
    """`path`, once its SHA256 shows that it is the pinned `what`."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    except OSError as error:
        raise BuildError(f"cannot read the {what} {path} ({error})") from error
    if digest.hexdigest() != pin["sha256"]:
        raise BuildError(f"{path} is not the {what} the AnyLoc export is pinned to, {pin['url']} "
                         f"(SHA256 {pin['sha256']})")
    return path


def download(pin: dict, path: Path, what: str) -> Path:
    """The pinned `what`, downloaded to `path`."""
    print(f"Downloading the {what}, {pin['url']}", flush=True)
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(pin["url"], timeout=DOWNLOAD_TIMEOUT_S) as response, \
                    open(path, "wb") as stream:
                shutil.copyfileobj(response, stream, 1 << 20)
            break
        except OSError as error:
            if attempt == DOWNLOAD_ATTEMPTS:
                raise BuildError(f"could not download {pin['url']} ({error}); without network access, pass a local "
                                 "copy") from error
            time.sleep(10 * attempt)
    return check_pinned(path, pin, what)


def extract_source(tarball: Path, folder: Path) -> Path:
    """The source tree of a GitHub archive, extracted into `folder`."""
    with tarfile.open(tarball) as archive:
        # The data filter, in the Pythons that have it, refuses members that would land outside `folder`.
        archive.extractall(folder, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    (tree,) = folder.iterdir()
    return tree


def python_version(python: str) -> tuple:
    try:
        result = subprocess.run([python, "-c", "import sys; print(*sys.version_info[:2])"], check=True,
                                capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise BuildError(f"cannot run --python {python} ({error})") from error
    return tuple(int(part) for part in result.stdout.split())


def venv_base(python, running: tuple) -> str:
    """The Python to make the venv from: `python`, else this one, else the newest python3.1x on PATH."""
    if python is not None:
        version = python_version(python)
        if version not in EXPORT_PYTHONS:
            raise BuildError(f"--python {python} is Python {'.'.join(map(str, version))}, but the export venv needs "
                             "Python 3.10 to 3.12")
        return python
    if running in EXPORT_PYTHONS:
        return sys.executable
    for major, minor in reversed(EXPORT_PYTHONS):
        found = shutil.which(f"python{major}.{minor}")
        if found:
            return found
    raise BuildError(f"the export venv needs Python 3.10 to 3.12, but this is Python {running[0]}.{running[1]} and "
                     "PATH has no python3.12, python3.11 or python3.10: install one, or pass --python")


def run(command: list, failure: str, **kwargs) -> None:
    """Run `command`; raise BuildError(`failure`) if it cannot start or fails."""
    try:
        subprocess.run([str(part) for part in command], check=True, **kwargs)
    except OSError as error:
        raise BuildError(f"{failure} ({error})") from error
    except subprocess.CalledProcessError as error:
        raise BuildError(f"{failure} (exit status {error.returncode})") from error


def make_venv(base: str, venv: Path) -> Path:
    """A venv of requirements.txt, made from `base`; returns its Python."""
    print("Installing requirements.txt into a temporary venv, about 1 GB", flush=True)
    run([base, "-m", "venv", venv],
        f"could not make a venv with {base}; it needs the venv module, for example the python3-venv package")
    python = venv / "bin" / "python"
    run([python, "-m", "pip", "install", "--disable-pip-version-check", "-r", HERE / "requirements.txt"],
        "could not install requirements.txt into the venv; it needs access to pypi.org and download.pytorch.org, or "
        "pip settings for local copies of the packages, such as PIP_NO_INDEX=1 and PIP_FIND_LINKS")
    return python


def export(python: Path, source: Path, checkpoint: Path, pins: dict, work: Path) -> tuple:
    """Step 1 of models/anyloc/README.md: the ONNX model and its reference arrays, written into `work`."""
    outputs = (work / "anyloc.onnx", work / "reference_input.npy", work / "reference_output.npy")
    # The export code from here only, and no bytecode written into an installed package.
    env = dict(os.environ, PYTHONPATH=str(HERE), PYTHONDONTWRITEBYTECODE="1")
    run([python, "-m", "anyloc_export.export_dinov2_onnx", "--dinov2_src", source, "--checkpoint", checkpoint,
         "--layer", pins["layer"], "--size", pins["size"], "--output", outputs[0],
         "--reference_image", HERE / "reference_image.png", "--reference_input", outputs[1],
         "--reference_output", outputs[2]],
        "the AnyLoc ONNX export failed", env=env)
    return outputs


def build(args: argparse.Namespace) -> None:
    missing = [name for name in ("anyloc_export", "export_pins.json", "reference_image.png", "requirements.txt")
               if not (HERE / name).exists()]
    if missing:
        raise BuildError(f"{HERE} has no {', '.join(missing)}: run the copy of this script that a cuVSLAM package "
                         "ships, or the one a build stages in anyloc/package")
    pins = json.loads((HERE / "export_pins.json").read_text())
    engine = args.engine.absolute()
    if not engine.parent.is_dir():
        raise BuildError(f"cannot write {engine}: {engine.parent} is not a folder")
    # Absolute, as pathlib turns "./anyloc_engine_builder" into a name that subprocess would look up on PATH.
    builder = args.builder.absolute()
    if not os.access(builder, os.X_OK):
        raise BuildError(f"{builder} is not an executable anyloc_engine_builder")
    base = venv_base(args.python, sys.version_info[:2])
    # Local copies first, so that a wrong one costs no download.
    if args.checkpoint is not None:
        check_pinned(args.checkpoint, pins["dinov2_checkpoint"], "DINOv2 checkpoint")
    if args.dinov2_source is not None and not args.dinov2_source.is_dir():
        check_pinned(args.dinov2_source, pins["dinov2_source"], "DINOv2 source")

    with tempfile.TemporaryDirectory(prefix="cuvslam-anyloc-") as folder:
        work = Path(folder)
        source = args.dinov2_source or download(pins["dinov2_source"], work / "dinov2.tar.gz", "DINOv2 source")
        if not source.is_dir():
            source = extract_source(source, work / "dinov2")
        checkpoint = args.checkpoint or download(pins["dinov2_checkpoint"], work / "dinov2_vits14_pretrain.pth",
                                                 "DINOv2 checkpoint")
        python = make_venv(base, work / "venv")
        onnx, reference_input, reference_output = export(python, source, checkpoint, pins, work)
        run([builder, f"--onnx={onnx}", f"--engine={engine}", f"--reference_input={reference_input}",
             f"--reference_output={reference_output}"],
            "anyloc_engine_builder did not write the engine")
    print(f"Kept {engine}; deleted the model, its reference arrays, the downloads and the venv")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        build(args)
    except BuildError as error:
        print(f"build_anyloc_engine.py: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
