"""Mouse output via Quartz events.

Set ``dry_run`` to record what would happen instead of touching the real
cursor - used by the tests and by the app before Accessibility is granted.
"""
from __future__ import annotations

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


class Cursor:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.events: list[RecordedEvent] = []
        self._held: set[str] = set()
        self._pos = self.location()

    # ---- helpers ---------------------------------------------------------
    def location(self) -> tuple[float, float]:
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return (float(loc.x), float(loc.y))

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
        if self._held:
            btn = next(iter(self._held))
            _, _, drag_type, mask = _BUTTON[btn]
            self._post(drag_type, x, y, mask)
        else:
            self._post(Quartz.kCGEventMouseMoved, x, y, Quartz.kCGMouseButtonLeft)

    # ---- buttons ---------------------------------------------------------
    def press(self, button: str = LEFT, click_count: int = 1) -> None:
        down, _, _, mask = _BUTTON[button]
        x, y = self._pos
        self._held.add(button)
        self._record(RecordedEvent("press", x, y, button, click_count))
        if not self.dry_run:
            self._post(down, x, y, mask, click_count)

    def release(self, button: str = LEFT, click_count: int = 1) -> None:
        _, up, _, mask = _BUTTON[button]
        x, y = self._pos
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
        ev = Quartz.CGEventCreateScrollWheelEvent(
            None, Quartz.kCGScrollEventUnitPixel, 2, idy, idx
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
