#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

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
uv venv --allow-existing --seed --python '>=3.12,<3.15' .env
source .env/bin/activate
pip install --upgrade pip
pip install --require-hashes -r "${SCRIPT_DIR}/../python_tools/requirements.txt"
pip install --no-deps --no-build-isolation -e "${SCRIPT_DIR}/../python_tools"
