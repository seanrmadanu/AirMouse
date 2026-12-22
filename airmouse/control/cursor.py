"""Mouse output via Quartz events.

Set ``dry_run`` to record what would happen instead of touching the real
cursor - used by the tests and by the app before Accessibility is granted.
"""
from __future__ import annotations

import math
import threading
from collections import deque
import time
from dataclasses import dataclass, field

import Quartz

LEFT, RIGHT, MIDDLE = "left", "right", "middle"

_BUTTON = {
    LEFT: (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp,
           Quartz.kCGEventLeftMouseDragged, Quartz.kCGMouseButtonLeft),
    RIGHT: (Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp,
            Quartz.kCGEventRightMouseDragged, Quartz.kCGMouseButtonRight),
    MIDDLE: (Quartz.kCGEventOtherMouseDown, Quartz.kCGEventOtherMouseUp,
             Quartz.kCGEventOtherMouseDragged, Quartz.kCGMouseButtonCenter),
}


@dataclass
class RecordedEvent:
    kind: str
    x: float = 0.0
    y: float = 0.0
    button: str = ""
    count: int = 0
    dx: float = 0.0
    dy: float = 0.0
    t: float = field(default_factory=time.perf_counter)


#: The camera delivers about 30 positions a second and the display draws 60 or
#: more, so moving only when a frame arrives looks like stepping. Between frames
#: the pointer glides to the newest aim at this rate and time constant.
GLIDE_HZ = 120.0
GLIDE_S = 0.016


class Cursor:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.events: list[RecordedEvent] = []
        self._held: set[str] = set()
        self._pos = self.location()
        self._shown = self._pos                 # where the pointer is drawn
        self._scroll_left = [0.0, 0.0]          # wheel travel still to send
        self._trail: deque[tuple[float, float]] = deque(maxlen=60)   # last places drawn
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._glider: threading.Thread | None = None

    # ---- helpers ---------------------------------------------------------
    def location(self) -> tuple[float, float]:
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return (float(loc.x), float(loc.y))

    def moved_by_user(self) -> bool:
        """True when the pointer is somewhere AirMouse did not put it lately."""
        if not self._trail:
            return False
        x, y = self.location()
        with self._lock:
            return all(abs(x - px) > 4 or abs(y - py) > 4 for px, py in self._trail)

    def adopt(self) -> None:
        """Take the pointer from wherever the user left it."""
        with self._lock:
            self._pos = self._shown = self.location()
            self._trail.clear()
            self._trail.append(self._shown)

    def _record(self, ev: RecordedEvent) -> None:
        self.events.append(ev)
        if len(self.events) > 4000:
            del self.events[:2000]

    def _post(self, event_type, x: float, y: float, button, click_count: int = 0) -> None:
        ev = Quartz.CGEventCreateMouseEvent(None, event_type, (x, y), button)
        if click_count:
            Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventClickState, click_count)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    @property
    def position(self) -> tuple[float, float]:
        return self._pos

    @property
    def held_buttons(self) -> set[str]:
        return set(self._held)

    # ---- motion ----------------------------------------------------------
    def move_to(self, x: float, y: float) -> None:
        """Move the pointer. While a button is held this emits drag events."""
        self._pos = (float(x), float(y))
        self._record(RecordedEvent("move", x, y))
        if self.dry_run:
            return
        with self._lock:
            self._show(self._pos)

    def glide_to(self, x: float, y: float) -> None:
        """Move smoothly. ``position``, and any click, is the destination at once."""
        if self.dry_run:
            self.move_to(x, y)
            return
        with self._lock:
            self._pos = (float(x), float(y))
            self._record(RecordedEvent("move", x, y))
        self._start_glide()

    def _start_glide(self) -> None:
        if self._glider is None:
            self._glider = threading.Thread(target=self._glide, name="airmouse-glide", daemon=True)
            self._glider.start()
        self._wake.set()

    def _glide(self) -> None:
        last = time.perf_counter()
        while True:
            if not self._wake.is_set():
                self._wake.wait()
                last = time.perf_counter() - 1.0 / GLIDE_HZ
            time.sleep(1.0 / GLIDE_HZ)
            now = time.perf_counter()
            with self._lock:
                self._glide_step(now - last)
            last = now

    def _glide_step(self, dt: float) -> None:
        share = 1.0 - math.exp(-dt / GLIDE_S)
        (x, y), (gx, gy) = self._shown, self._pos
        moving = (x, y) != (gx, gy)
        if moving:
            near = math.hypot(gx - x, gy - y) < 0.5
            self._show((gx, gy) if near else (x + (gx - x) * share, y + (gy - y) * share))
        step = [0, 0]
        for i, left in enumerate(self._scroll_left):
            step[i] = int(left) if abs(left) <= 2 else int(round(left * share)) or int(math.copysign(1, left))
            self._scroll_left[i] -= step[i]
        if any(step):
            self._post_scroll(*step)
        if not moving and not any(step):
            self._wake.clear()

    def _show(self, point: tuple[float, float]) -> None:
        x, y = self._shown = point
        self._trail.append(point)
        if self._held:
            btn = next(iter(self._held))
            _, _, drag_type, mask = _BUTTON[btn]
            self._post(drag_type, x, y, mask)
        else:
            self._post(Quartz.kCGEventMouseMoved, x, y, Quartz.kCGMouseButtonLeft)

    # ---- buttons ---------------------------------------------------------
    def press(self, button: str = LEFT, click_count: int = 1) -> None:
        down, _, _, mask = _BUTTON[button]
        with self._lock:
            x, y = self._pos
            if not self.dry_run and self._shown != self._pos:
                self._show(self._pos)       # arrive first, then click
            self._held.add(button)
            self._record(RecordedEvent("press", x, y, button, click_count))
            if not self.dry_run:
                self._post(down, x, y, mask, click_count)

    def release(self, button: str = LEFT, click_count: int = 1) -> None:
        _, up, _, mask = _BUTTON[button]
        with self._lock:
            x, y = self._pos
            if not self.dry_run and self._shown != self._pos:
                self._show(self._pos)
            self._held.discard(button)
            self._record(RecordedEvent("release", x, y, button, click_count))
            if not self.dry_run:
                self._post(up, x, y, mask, click_count)

    def click(self, button: str = LEFT, count: int = 1, *, first_count: int = 1) -> None:
        for i in range(first_count, count + 1):
            self.press(button, i)
            if not self.dry_run:
                time.sleep(0.012)
            self.release(button, i)
            if i < count and not self.dry_run:
                time.sleep(0.04)
        self._record(RecordedEvent("click", *self._pos, button, count))

    def double_click(self, button: str = LEFT) -> None:
        self.click(button, 2)

    def drag_start(self, button: str = LEFT) -> None:
        if button not in self._held:
            self.press(button)

    def drag_end(self, button: str = LEFT) -> None:
        if button in self._held:
            self.release(button)

    def release_all(self) -> None:
        with self._lock:
            self._scroll_left = [0.0, 0.0]
            self._pos = self._shown         # stop where the pointer is drawn
        for b in list(self._held):
            self.release(b)

    # ---- scrolling -------------------------------------------------------
    def scroll(self, dx: float = 0.0, dy: float = 0.0) -> None:
        idy, idx = int(round(dy)), int(round(dx))
        if idy == 0 and idx == 0:
            return
        self._record(RecordedEvent("scroll", *self._pos, dx=idx, dy=idy))
        if self.dry_run:
            return
        with self._lock:
            for i, d in enumerate((idx, idy)):
                if d * self._scroll_left[i] < 0:
                    self._scroll_left[i] = 0.0      # turning round takes effect at once
                self._scroll_left[i] += d
        self._start_glide()

    def _post_scroll(self, idx: int, idy: int) -> None:
        ev = Quartz.CGEventCreateScrollWheelEvent(
            None, Quartz.kCGScrollEventUnitPixel, 2, idy, idx
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
