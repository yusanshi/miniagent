#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

PIP_ARGS=(install --no-build-isolation -e "$ROOT_DIR")

if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
    PIP_ARGS=(install --user --break-system-packages --no-build-isolation -e "$ROOT_DIR")
fi

"$PYTHON" -m pip "${PIP_ARGS[@]}" "$@"
