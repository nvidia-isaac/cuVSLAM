#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if ! command -v uv &> /dev/null; then
    echo "uv not found. Install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

# cuvslam-tools needs Python 3.11 or newer, which uv provides even where the system Python is older. A rerun keeps
# the environment and what else is installed in it, such as the cuvslam binding, unless it is a Python 3.10 one.
if [ -x .env/bin/python ] && ! .env/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2> /dev/null; then
    echo "Removing the Python 3.10 environment in .env..."
    rm -rf .env
fi
uv venv --allow-existing --managed-python --seed --python 3.12 .env
source .env/bin/activate
pip install --upgrade pip
pip install -e "${SCRIPT_DIR}/../python_tools"
