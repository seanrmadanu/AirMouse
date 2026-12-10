"""Threaded webcam capture: always hand out the newest frame, never a stale queue."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .. import permissions


class CameraError(RuntimeError):
    pass


#: Raised instead of letting OpenCV request camera access itself. Doing that from
#: the UI thread aborts the process on a GIL assertion, so authorization is always
#: settled through AVFoundation before any capture object is created.
NOT_AUTHORIZED = (
    "AirMouse does not have camera access yet.\n"
    "Grant it in Settings > Permissions, or enable {who} under\n"
    "System Settings > Privacy & Security > Camera, then relaunch."
)


def list_cameras(limit: int = 5) -> list[int]:
    """Indices that can actually be opened. Slow, so call it sparingly."""
    if not permissions.camera_ready():
        return []
    found = []
    for i in range(limit):
        cap = cv2.VideoCapture(i)
        try:
            if cap.isOpened() and cap.read()[0]:
                found.append(i)
        finally:
            cap.release()
    return found


class Camera:
    """Background capture thread with a latest-frame-wins slot."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, mirror: bool = True):
        self.index, self.width, self.height, self.mirror = index, width, height, mirror
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stamp: float = 0.0
        self._seq: int = 0
        self._fps: float = 0.0
        self.error: str | None = None

    # ---- lifecycle -------------------------------------------------------
    def open(self) -> None:
        if not permissions.camera_ready():
            raise CameraError(NOT_AUTHORIZED.format(who=permissions.host_app()))
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Could not open camera {self.index}. Another app may be using it, "
                f"or that index may not exist - try Detect cameras in Settings."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        self._cap = cap
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="airmouse-camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._cap is not None
        misses = 0
        last = time.perf_counter()
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                misses += 1
                if misses > 60:
                    self.error = "Camera stopped delivering frames."
                    break
                time.sleep(0.01)
                continue
            misses = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            dt = now - last
            last = now
            with self._lock:
                self._frame = frame
                self._stamp = now
                self._seq += 1
                if dt > 0:
                    self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps else 1.0 / dt

    def read(self) -> tuple[np.ndarray | None, float, int]:
        """Latest (frame, timestamp, sequence). Frame is a shared buffer - copy to keep it."""
        with self._lock:
            return self._frame, self._stamp, self._seq

    @property
    def fps(self) -> float:
        with self._lock:
            return self._fps

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._frame = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
