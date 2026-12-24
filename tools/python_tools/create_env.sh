#!/bin/bash

# Create and setup virtual environment for PyCuVSLAM tools
# Usage: ./create_env.sh

set -e  # Exit on error

if ! command -v uv &> /dev/null; then
    echo "uv not found. Install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

SCRIPT_FULL_PATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# uv takes the Python from requires-python in pyproject.toml, downloading one where the system has none, and installs
# exactly uv.lock. --inexact keeps what else is installed in .env, such as the cuvslam binding; an .env whose Python
# is outside requires-python is recreated.
echo "Creating virtual environment and installing cuvslam-tools..."
UV_PROJECT_ENVIRONMENT="$PWD/.env" uv sync --locked --inexact --extra pdf --project "$SCRIPT_FULL_PATH"

echo ""
echo "✓ Virtual environment created and dependencies installed!"
echo ""
echo "To activate the environment, run:"
echo "  source .env/bin/activate"
echo ""
echo "To deactivate, run:"
echo "  deactivate"
