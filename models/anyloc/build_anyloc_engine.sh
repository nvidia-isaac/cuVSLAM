#!/usr/bin/env bash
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

# Build the AnyLoc TensorRT engine for this GPU and TensorRT from the pinned DINOv2 model; see README.md.
#
# Usage: build_anyloc_engine.sh <anyloc_engine_builder> <reference image> <engine> [<work folder>]
#
# The reference image is test_data/sof/left.png in the source tree, reference_image.png next to this script in the
# packages. Without a work folder only the engine is kept. A work folder keeps the downloads, the export venv, the ONNX
# model and its reference arrays, and a rerun reuses the downloads and the venv; as the script runs that venv's Python,
# the work folder must be one only you can write to. Needs curl, flock and uv. The CMake build sets ANYLOC_LAYER and
# ANYLOC_INPUT_SIZE.

set -euo pipefail

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "Usage: $0 <anyloc_engine_builder> <reference image> <engine> [<work folder>]" >&2
  exit 2
fi
if ! command -v uv > /dev/null; then
  echo "$0 needs uv: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

builder=$(realpath -e "$1")
image=$(realpath -e "$2")
# As given: the builder renames the engine over this path, which replaces a symlink there rather than its target.
engine=$3
here=$(dirname "$(realpath "$0")")
layer=${ANYLOC_LAYER:-9}
size=${ANYLOC_INPUT_SIZE:-322}
if [ "$#" -eq 4 ]; then
  work=$(realpath -m "$4")
  mkdir -p "$work"
  # One run at a time per work folder: a run deletes and rewrites what another reads.
  exec 9> "$work/.lock"
  flock 9
else
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
fi

# fetch <url> <sha256> <file>: download <url> to <file>, unless <file> already has that SHA256.
fetch() {
  if ! echo "$2  $3" | sha256sum --check --status 2> /dev/null; then
    curl --fail --location --retry 3 --output "$3.part" "$1"
    if ! echo "$2  $3.part" | sha256sum --check --status; then
      echo "$1 is not the pinned file, SHA256 $2" >&2
      exit 1
    fi
    mv "$3.part" "$3"
  fi
}
dinov2_commit=7764ea0f912e53c92e82eb78a2a1631e92725fc8
fetch "https://github.com/facebookresearch/dinov2/archive/$dinov2_commit.tar.gz" \
  c27dcdaf50e9fb5bbdf2bb529da357716372e19c6afab17d5350f3f0094aed4b "$work/dinov2-$dinov2_commit.tar.gz"
fetch https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth \
  b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9 "$work/dinov2_vits14_pretrain.pth"
rm -rf "$work/dinov2"
mkdir "$work/dinov2"
tar --extract --file "$work/dinov2-$dinov2_commit.tar.gz" --directory "$work/dinov2" --strip-components 1

# The pinned numpy has wheels up to Python 3.12 only, and the last Pillow for Python 3.10 has unfixed vulnerabilities;
# uv downloads a Python 3.11 or 3.12 when the machine has none.
# unsafe-best-match chooses among both indexes as pip does: the PyTorch index holds older copies of PyPI packages.
# A Python 3.10 venv from an older run would keep its packages, that Pillow among them, next to the new ones.
if [ -x "$work/venv/bin/python" ] \
    && ! "$work/venv/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2> /dev/null; then
  rm -rf "$work/venv"
fi
# The venv links to its Python, so a downloaded one goes into the work folder: uv's default, under HOME, may not
# outlive this run (the CMake build's container), and the CTest run uses the venv later.
if ! uv python find '>=3.11,<3.13' > /dev/null 2>&1; then
  export UV_PYTHON_INSTALL_DIR="$work/python"
fi
uv venv --quiet --allow-existing --python '>=3.11,<3.13' "$work/venv"
uv pip sync --quiet --python "$work/venv/bin/python" --index-strategy unsafe-best-match "$here/requirements.txt"

model="$work/anyloc_vits14_l${layer}_value_${size}"
PYTHONPATH="$here" PYTHONDONTWRITEBYTECODE=1 "$work/venv/bin/python" -m anyloc_export.export_dinov2_onnx \
  --dinov2_src "$work/dinov2" --checkpoint "$work/dinov2_vits14_pretrain.pth" --layer "$layer" --size "$size" \
  --output "$model.onnx" --reference_image "$image" \
  --reference_input "${model}_reference_input.npy" --reference_output "${model}_reference_output.npy"
"$builder" --onnx="$model.onnx" --engine="$engine" \
  --reference_input="${model}_reference_input.npy" --reference_output="${model}_reference_output.npy"
