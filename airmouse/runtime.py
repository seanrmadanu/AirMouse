"""Owns the camera, the detector and the engine, and runs them off the UI thread."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import HABITS_PATH, HOME, Settings
from .control.cursor import Cursor
from .control.keyboard import Keyboard
from .control.screen import ScreenMapper
from .control.targets import ClickHabits, DesktopTargets
from .engine.bindings import BindingStore
from .engine.engine import Engine, EngineStatus
from .vision.camera import Camera, CameraError
from .vision.landmarker import HandTracker
from .vision.library import PoseLibrary
from .vision.primary import PrimaryHand
from .vision.zoom import Zoom


PREVIEW_WIDTH = 640


def _swipe_log(line: str) -> None:
    """Stroke speeds only, kept small, to tune swipes from real use."""
    path = HOME / "swipes.log"
    try:
        if path.exists() and path.stat().st_size > 200_000:
            path.unlink()
        with open(path, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {line}\n")
    except OSError:
        pass


@dataclass
class Snapshot:
    status: EngineStatus
    frame: np.ndarray | None
    fps: float
    detect_ms: float


class Runtime:
    """Background pipeline: camera -> landmarks -> engine -> cursor."""

    def __init__(
        self,
        settings: Settings,
        library: PoseLibrary,
        bindings: BindingStore,
        dry_run: bool = False,
    ):
        self.settings = settings
        self.library = library
        self.bindings = bindings
        self.dry_run = dry_run

        self.cursor = Cursor(dry_run=dry_run)
        self.keyboard = Keyboard(dry_run=dry_run)
        self.mapper = ScreenMapper(settings.pointer.region)
        self.engine = Engine(settings, library, bindings, self.cursor, self.keyboard, self.mapper)

        if not dry_run:
            desktop = DesktopTargets()
            self.engine.pointer.snap.desktop = desktop
            self.engine.pointer.snap.habits = ClickHabits(HABITS_PATH)
            self.engine.window_title_bar = desktop.title_bar
            self.engine.swipe.log = _swipe_log

        self.primary = PrimaryHand(settings.camera.primary_hand)
        self.zoom = Zoom()
        self.camera: Camera | None = None
        self.tracker: HandTracker | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._snapshot = Snapshot(EngineStatus(), None, 0.0, 0.0)
        self._last_seq = -1
        self.error: str | None = None
        self.started = False
        #: Set by the UI while a pose is being recorded; receives every HandFeatures.
        self.sample_sink = None

    # ---- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self.started:
            return
        self.error = None
        cam = self.settings.camera
        try:
            self.camera = Camera(cam.index, cam.width, cam.height, cam.mirror)
            self.camera.open()
            self.tracker = HandTracker(
                max_hands=cam.max_hands,
                detection_confidence=cam.detection_confidence,
                tracking_confidence=cam.tracking_confidence,
                mirrored_input=cam.mirror,
            )
        except CameraError as e:
            self.error = str(e)
            self._teardown()
            return
        except Exception as e:
            self.error = f"Could not start hand tracking: {e}"
            self._teardown()
            return

        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="airmouse-engine", daemon=True)
        self._thread.start()
        self.started = True

    def _teardown(self) -> None:
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.engine.set_control(False)
        self.engine.pointer.snap.habits.save()
        self._teardown()
        self.started = False

    def restart(self) -> None:
        was_on = self.settings.control_enabled
        self.stop()
        self.start()
        if was_on and self.error is None:
            self.engine.set_control(True)

    # ---- main loop -------------------------------------------------------
    def _loop(self) -> None:
        t0 = time.perf_counter()
        fps = 0.0
        last = t0
        while not self._stop.is_set():
            if self.camera is None or self.tracker is None:
                break
            frame, stamp, seq = self.camera.read()
            if frame is None or seq == self._last_seq:
                time.sleep(0.004)
                continue
            self._last_seq = seq

            now = time.perf_counter()
            d0 = now
            try:
                hands = self.tracker.detect(frame, int((now - t0) * 1000), self.zoom.window)
            except Exception as e:
                self.error = f"Hand tracking failed: {e}"
                break
            detect_ms = (time.perf_counter() - d0) * 1000.0

            if self.primary.side != self.settings.camera.primary_hand:
                # One empty frame releases anything the old hand was holding.
                self.primary.set_side(self.settings.camera.primary_hand)
                feat = None
            else:
                feat = self.primary.pick([h for h in hands if self.zoom.accept(h.score)], now)
            self.zoom.update(None if feat is None else feat.palm_center,
                             0.0 if feat is None else feat.scale, now)
            if feat is not None and self.sample_sink is not None:
                try:
                    self.sample_sink(feat)
                except Exception:
                    pass

            status = self.engine.process(feat, now, self.primary.other if feat is not None else None)

            dt = now - last
            last = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            # The preview needs far less detail than the tracker.
            h, w = frame.shape[:2]
            view = frame if w <= PREVIEW_WIDTH else cv2.resize(
                frame, (PREVIEW_WIDTH, round(h * PREVIEW_WIDTH / w)), interpolation=cv2.INTER_LINEAR)
            with self._lock:
                self._snapshot = Snapshot(status, view, fps, detect_ms)

            if self.camera is not None and self.camera.error:
                self.error = self.camera.error
                break

        self.engine.set_control(False)

    # ---- access ----------------------------------------------------------
    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    @property
    def control_enabled(self) -> bool:
        return self.settings.control_enabled

    def set_control(self, on: bool) -> None:
        self.engine.set_control(on)

    def apply_settings(self) -> None:
        self.engine.reload_settings()
