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

# Keep to one copy and one Terminal window. Only copies started by this script
# are touched, and only windows named after it whose program has finished.
PIDFILE="$HOME/.airmouse/airmouse.pid"
is_airmouse() { ps -p "$1" -o command= 2>/dev/null | grep -q -- "-m airmouse"; }
close_finished_windows() {
  [ "${TERM_PROGRAM:-}" = "Apple_Terminal" ] || return 0
  osascript >/dev/null 2>&1 <<'APPLESCRIPT' || true
tell application "Terminal"
  repeat with i in (get id of windows)
    try
      set w to window id i
      if (name of w contains "airmouse.command") and (count tabs of w) is 1 and not (busy of selected tab of w) then close w saving no
    end try
  end repeat
end tell
APPLESCRIPT
}

if [ $# -eq 0 ]; then
  old="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [ -n "$old" ] && is_airmouse "$old"; then
    kill "$old" 2>/dev/null || true
    for _ in $(seq 50); do is_airmouse "$old" || break; sleep 0.1; done
    if is_airmouse "$old"; then kill -9 "$old" 2>/dev/null || true; fi
    sleep 1       # let the old window's shell finish
  fi
  close_finished_windows
  "$VENV/bin/python" -m airmouse &
  pid=$!
  echo "$pid" > "$PIDFILE"
  trap 'kill "$pid" 2>/dev/null || true' HUP INT TERM
  status=0
  wait "$pid" || status=$?
  if [ "$(cat "$PIDFILE" 2>/dev/null)" = "$pid" ]; then rm -f "$PIDFILE"; fi
  # Leave the window open after a failure so its message can be read.
  if [ "$status" -eq 0 ]; then
    (trap '' HUP; sleep 2; close_finished_windows) >/dev/null 2>&1 &
  fi
  exit "$status"
fi
exec "$VENV/bin/python" -m airmouse "$@"
