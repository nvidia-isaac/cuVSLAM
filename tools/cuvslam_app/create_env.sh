#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if ! command -v uv &> /dev/null; then
    echo "uv not found. Install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

# uv takes the Python from requires-python in ../python_tools/pyproject.toml and installs exactly its uv.lock.
# --inexact keeps what else is installed in .env, such as the cuvslam binding.
UV_PROJECT_ENVIRONMENT="${SCRIPT_DIR}/.env" uv sync --locked --inexact --extra pdf --project "${SCRIPT_DIR}/../python_tools"
