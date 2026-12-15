#!/usr/bin/env bash
# Launch AirMouse. Double-click this in Finder, or run it from Terminal.
#
# macOS attributes Camera and Accessibility permission to the app that starts the
# process, so launching from Terminal (or by double-clicking this file, which
# opens Terminal) keeps the grants attached to Terminal rather than to some other
# host application.
set -euo pipefail
cd "$(dirname "$0")"

# The virtualenv lives outside the project folder. ~/Documents syncs to iCloud,
# which offloads files it thinks are unused; Python then blocks on every import
# while iCloud downloads them, and the window shows "Not Responding".
VENV="${AIRMOUSE_VENV:-$HOME/.airmouse/venv}"
if [ ! -x "$VENV/bin/python" ]; then
  echo "Setting up AirMouse for the first time..."
  mkdir -p "$(dirname "$VENV")"
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install -r requirements.txt
fi

# Keep compiled bytecode out of iCloud too.
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$HOME/.airmouse/pycache}"
exec "$VENV/bin/python" -m airmouse "$@"
