#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export ANONYMIZED_TELEMETRY="False"
export HF_HUB_OFFLINE=1
base=$(mktemp -d "$PWD/.venv/pytest-XXXXXXXX")
.venv/bin/ruff check .
exec .venv/bin/python -m pytest -m 'not live' --basetemp="$base/run" --cov=insurance_poc --cov=kavach --cov-fail-under=90 -o junit_family=legacy
