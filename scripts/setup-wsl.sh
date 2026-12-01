#!/usr/bin/env bash
# Fresh-machine setup: create the WSL venv and install the pinned engine deps.
# Run inside WSL:  bash scripts/setup-wsl.sh
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV=${VENV:-$HOME/.venvs/vllm}

if ! command -v python3 >/dev/null; then
  echo "python3 not found — this script is meant to run inside WSL Ubuntu, not Windows." >&2
  exit 1
fi

python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/pip" install -r "$REPO/requirements.txt"

echo
echo "venv:      $VENV"
echo "vllm:      $("$VENV/bin/vllm" --version)"
echo "python:    $("$VENV/bin/python" --version)"
echo
echo "Next: $REPO/scripts/serve.sh"
