#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export UV_CACHE_DIR="$PWD/.uv-cache"
if [[ ! -x .venv/bin/python ]]; then
    uv venv --no-python-downloads --python "${1:-3.13.5}" .venv
fi
uv pip install --python .venv/bin/python --require-hashes -r requirements/kavach-ubuntu.lock
uv pip check --python .venv/bin/python
