#!/bin/bash

# Create and setup virtual environment for PyCuVSLAM tools
# Usage: ./create_env.sh

set -e  # Exit on error

if ! command -v uv &> /dev/null; then
    echo "uv not found. Install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

# cuvslam-tools needs Python 3.12 or newer, which uv provides even where the system Python is older. A rerun keeps
# the environment and what else is installed in it, such as the cuvslam binding, unless its Python is older.
if [ -x .env/bin/python ] && ! .env/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2> /dev/null; then
    echo "Removing the environment in .env, whose Python is older than 3.12..."
    rm -rf .env
fi
echo "Creating virtual environment..."
uv venv --allow-existing --seed --python '>=3.12,<3.15' .env

echo "Activating virtual environment..."
source .env/bin/activate

echo "Installing pycuvslam-tools and its dependencies..."
pip install --upgrade pip

SCRIPT_FULL_PATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
pip install --require-hashes -r "$SCRIPT_FULL_PATH/requirements.txt"
pip install --no-deps --no-build-isolation -e "$SCRIPT_FULL_PATH"

echo ""
echo "✓ Virtual environment created and dependencies installed!"
echo ""
echo "To activate the environment, run:"
echo "  source .env/bin/activate"
echo ""
echo "To deactivate, run:"
echo "  deactivate"
