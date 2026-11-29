#!/usr/bin/env bash
# One command to open the experiment UI at http://localhost:8501 (first run installs into .venv-ui, ~3 min).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -x .venv-ui/bin/python ]; then
  echo "First run: creating .venv-ui and installing packages..."
  PYBIN=$(command -v python3.11 || command -v python3.12 || command -v python3)
  "$PYBIN" -m venv .venv-ui
  .venv-ui/bin/pip install -q --upgrade pip
  .venv-ui/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  .venv-ui/bin/pip install -q -r requirements-ci.txt -r ui/requirements.txt
fi
[ "${1:-}" = "--install-only" ] && exit 0
exec .venv-ui/bin/python -m streamlit run ui/app.py --server.port "${PORT:-8501}" --server.headless false
