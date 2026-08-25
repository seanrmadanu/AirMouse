#!/usr/bin/env bash
# Launch AirMouse. Double-click this in Finder, or run it from Terminal.
#
# macOS attributes Camera and Accessibility permission to the app that starts the
# process, so launching from Terminal (or by double-clicking this file, which
# opens Terminal) keeps the grants attached to Terminal rather than to some other
# host application.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "Setting up AirMouse for the first time..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python -m airmouse "$@"
