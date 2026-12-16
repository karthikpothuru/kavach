#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src"
export ANONYMIZED_TELEMETRY="False"
export KAVACH_PROVIDER_MODE=offline
if [[ $# -gt 0 ]]; then
    export KAVACH_PROVIDER_CONFIG="$1"
    export KAVACH_PROVIDER_MODE=live
fi
exec .venv/bin/python -m streamlit run src/kavach/ui.py --server.address 127.0.0.1 --server.port "${PORT:-8501}" --browser.gatherUsageStats false
