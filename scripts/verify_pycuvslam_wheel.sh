#!/bin/bash
# Checks the wheels in /output/wheel, in the cuvslam:local container that verify_pycuvslam_wheel_in_docker.sh starts
# with the source tree at /cuvslam. Each wheel passes twine check --strict, abi3 wheels also abi3audit, and installs
# into a fresh venv of the Python of its tag, abi3 wheels also of the newest Python the package declares, and imports
# without TensorRT; with EXPECTED_VERSION and EXPECTED_GIT_SHA, get_version() has to name that clean revision. The abi3
# wheel then runs TestBuildAnyLocEngine with the TensorRT of its tensorrt extra and the image's hidden, or where the
# extra has none for the platform (Jetson Orin) with the image's, which is JetPack's.
set -euo pipefail

EXPECTED_VERSION="${EXPECTED_VERSION:-}"
EXPECTED_GIT_SHA="${EXPECTED_GIT_SHA:-}"

cd /tmp
newest_python=$(sed -n 's/^ *"Programming Language :: Python :: \(3\.[0-9]*\)",$/\1/p' /cuvslam/python/pyproject.toml |
  sort -V | tail -n 1)
if [ -z "$newest_python" ]; then
  echo "No Python version classifier in /cuvslam/python/pyproject.toml" >&2
  exit 1
fi

# Empty TensorRT libraries first on the library path hide the image's, as in TestVprWithoutTensorRt
no_tensorrt=$(mktemp -d)
touch "$no_tensorrt/libnvinfer.so.10" "$no_tensorrt/libnvonnxparser.so.10"
without_tensorrt=(env "LD_LIBRARY_PATH=$no_tensorrt${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
if "${without_tensorrt[@]}" python3 -c "import ctypes; ctypes.CDLL('libnvinfer.so.10')" 2>/dev/null; then
  echo "The empty libnvinfer did not hide the image's TensorRT" >&2
  exit 1
fi

check_version() {  # <version that get_version() reports>
  local revision=${1#"$EXPECTED_VERSION+"}
  if [ "$revision" = "$1" ] || [[ "$revision" == *-modified ]] || [ "${#revision}" -lt 7 ] ||
     [[ "${EXPECTED_GIT_SHA,,}" != "${revision,,}"* ]]; then
    echo "get_version() reports $1, not $EXPECTED_VERSION+ a clean revision of $EXPECTED_GIT_SHA" >&2
    exit 1
  fi
}

check_anyloc_engine() {  # <wheel> <distribution> <python> <platform tag>
  local file=${1##*/} run=()
  local venv=/tmp/venv-anyloc-${file%.whl}
  uv venv -q --managed-python --python "$3" "$venv"
  uv pip install -q --python "$venv" "$2[tensorrt] @ file://$1" -r /cuvslam/python/tests/requirements.txt
  # The tensorrt extra has TensorRT for every platform but CUDA 12 on aarch64, Jetson Orin, whose JetPack has it
  if [ "$2" != cuvslam_cu12 ] || [[ "$4" != *_aarch64 ]]; then
    if ! "$venv/bin/python" -c "import importlib.util, sys; sys.exit(not importlib.util.find_spec('tensorrt_libs'))"; then
      echo "$file: the tensorrt extra installed no TensorRT" >&2
      exit 1
    fi
    run=("${without_tensorrt[@]}")
  fi
  (cd /cuvslam/python/tests && "${run[@]}" "$venv/bin/python" -m unittest -v test_vpr.TestBuildAnyLocEngine) 2>&1 |
    tee /tmp/anyloc-test.txt
  if grep -q skipped /tmp/anyloc-test.txt; then
    echo "TestBuildAnyLocEngine was skipped" >&2
    exit 1
  fi
}

for wheel in /output/wheel/*.whl; do
  name=$(basename "$wheel")
  # <distribution>-<version>-<python tag>-<abi tag>-<platform tag>; a build tag would shift the fields
  IFS=- read -r distribution _ python_tag abi_tag platform_tag <<< "${name%.whl}"
  if [[ ! "$python_tag" =~ ^cp3[0-9]+$ ]]; then
    echo "$name is not named <distribution>-<version>-cp3<minor>-<abi>-<platform>.whl" >&2
    exit 1
  fi
  twine check --strict "$wheel"
  pythons=("3.${python_tag#cp3}")
  if [ "$abi_tag" = abi3 ]; then
    abi3audit "$wheel"
    pythons+=("$newest_python")
  fi
  for python in "${pythons[@]}"; do
    venv="/tmp/venv-${name%.whl}-$python"
    uv venv -q --managed-python --python "$python" "$venv"
    uv pip install -q --python "$venv" "$wheel"
    version=$("${without_tensorrt[@]}" "$venv/bin/python" -c "import cuvslam; print(cuvslam.get_version()[0])")
    if [ -n "$EXPECTED_VERSION" ]; then
      check_version "$version"
    fi
    echo "$name on Python $python: cuvslam $version"
  done
  if [ "$abi_tag" = abi3 ]; then
    check_anyloc_engine "$wheel" "$distribution" "${pythons[0]}" "$platform_tag"
  fi
done
