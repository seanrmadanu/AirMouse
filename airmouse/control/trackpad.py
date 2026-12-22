"""Send the gestures a trackpad makes: zoom, rotate and smart zoom.

macOS has no public call for these. They are built as the same low-level
gesture events a trackpad produces, so they work wherever the trackpad's do.
"""
from __future__ import annotations

import Quartz

_GESTURE = 29                       # NSEventTypeGesture
_KIND, _AMOUNT, _TURN, _PHASE = 110, 113, 114, 132
_ROTATION, _ZOOM, _ZOOM_TOGGLE = 5, 8, 22
BEGAN, CHANGED, ENDED = 1, 2, 4


def build(kind: int, amount: float = 0.0, phase: int | None = None):
    event = Quartz.CGEventCreate(None)      # carries the pointer's position
    Quartz.CGEventSetType(event, _GESTURE)
    Quartz.CGEventSetIntegerValueField(event, _KIND, kind)
    if phase is not None:
        Quartz.CGEventSetIntegerValueField(event, _PHASE, phase)
        Quartz.CGEventSetDoubleValueField(event, _TURN if kind == _ROTATION else _AMOUNT, amount)
    return event


class Trackpad:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.events: list[tuple[str, float]] = []
        self._going: str | None = None

    def _post(self, name: str, kind: int, amount: float = 0.0, phase: int | None = None) -> None:
        self.events.append((name, amount))
        del self.events[:-2000]
        if not self.dry_run:
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, build(kind, amount, phase))

    def _continue(self, name: str, kind: int, amount: float) -> None:
        if self._going != name:
            self.end()
            self._going = name
            self._post(name + " began", kind, 0.0, BEGAN)
        if amount:
            self._post(name, kind, amount, CHANGED)

    def zoom(self, amount: float) -> None:
        """Positive enlarges; 0.1 is ten percent."""
        self._continue("zoom", _ZOOM, amount)

    def rotate(self, degrees: float) -> None:
        """Positive turns counterclockwise."""
        self._continue("rotate", _ROTATION, degrees)

    def end(self) -> None:
        if self._going is not None:
            name, self._going = self._going, None
            self._post(name + " ended", _ZOOM if name == "zoom" else _ROTATION, 0.0, ENDED)

    def smart_zoom(self) -> None:
        self._post("smart zoom", _ZOOM_TOGGLE)
