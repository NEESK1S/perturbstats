#!/usr/bin/env bash
# Sets up the environment and runs the checks. Safe to run at the start of every sitting.
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --quiet uv
fi
if [ -f pyproject.toml ]; then
  uv sync --all-extras --quiet
  uv run pytest -q || echo "init.sh: tests are failing; fix them before new work."
else
  echo "init.sh: no pyproject.toml yet; start with SETUP-01."
fi
python3 scripts/checklist_status.py
