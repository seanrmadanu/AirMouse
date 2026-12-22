"""Record the main screen, without sound, with the recorder built into macOS.

It runs as its own program and uses the video hardware, so tracking keeps its
speed. Recordings stay on this Mac.
"""
from __future__ import annotations

import signal
import subprocess
import time
from pathlib import Path

FOLDER = Path.home() / "Movies" / "AirMouse"
TOOL = "/usr/sbin/screencapture"
#: A forgotten recording stops by itself.
LIMIT_S = 30 * 60


def allowed() -> bool:
    try:
        import Quartz
        return bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        return True         # cannot tell; let the attempt decide


def ask() -> None:
    """Have macOS show its prompt and list the app under Screen Recording."""
    try:
        import Quartz
        Quartz.CGRequestScreenCaptureAccess()
    except Exception:
        pass


def new_path(folder: Path = FOLDER, now: float | None = None) -> Path:
    stamp = time.strftime("%Y-%m-%d-%H%M%S", time.localtime(now))
    return folder / f"airmouse-{stamp}.mov"


class ScreenRecorder:
    def __init__(self, folder: Path = FOLDER, command: tuple[str, ...] = (TOOL, "-v", "-x", "-C", "-m")):
        self.folder, self.command = folder, command
        self.path: Path | None = None
        self._process: subprocess.Popen | None = None
        self._stopping = False
        self._started = 0.0

    @property
    def active(self) -> bool:
        return self._process is not None and not self._stopping

    @property
    def busy(self) -> bool:
        return self._process is not None

    @property
    def seconds(self) -> float:
        return time.monotonic() - self._started if self._process is not None else 0.0

    def start(self) -> None:
        if self._process is not None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = new_path(self.folder)
        self._process = subprocess.Popen(
            [*self.command, str(self.path)], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._stopping, self._started = False, time.monotonic()

    def stop(self) -> None:
        if self.active:
            self._stopping = True
            self._process.send_signal(signal.SIGINT)    # finishes the file, then exits

    def finished(self) -> Path | bool | None:
        """None while running; then once the saved file, or False if there is none."""
        if self._process is None:
            return None
        if self.active and self.seconds > LIMIT_S:
            self.stop()
        if self._process.poll() is None:
            return None
        self._process = None
        path = self.path
        return path if path is not None and path.exists() and path.stat().st_size > 0 else False

    def close(self) -> None:
        """Stop and wait, so quitting never leaves half a file."""
        self.stop()
        if self._process is not None:
            try:
                self._process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self._process.kill()
