#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec bash deployment/ubuntu/common.sh rotate_credentials "$@"
