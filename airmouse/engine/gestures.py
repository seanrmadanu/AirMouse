"""Turning per-frame detections into stable, discrete gesture events."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class GestureEvent:
    name: str                      # "pose:peace", "pinch:tap", ...
    kind: Literal["enter", "exit", "fire"]
    t: float
    detail: dict = field(default_factory=dict)


class PoseStabilizer:
    """Suppresses flicker: a pose must persist before it is believed.

    Raw per-frame classification rattles between neighbouring shapes during the
    transition as fingers move, which would fire actions the user never meant.
    """

    def __init__(self, hold_s: float = 0.12):
        self.hold_s = hold_s
        self.stable: str = "none"
        self._candidate: str = "none"
        self._since: float = 0.0

    def reset(self) -> None:
        self.stable = "none"
        self._candidate = "none"
        self._since = 0.0

    def update(self, pose: str, t: float) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        if pose != self._candidate:
            self._candidate = pose
            self._since = t
            return events
        if self._candidate != self.stable and (t - self._since) >= self.hold_s:
            if self.stable != "none":
                events.append(GestureEvent(f"pose:{self.stable}", "exit", t))
            self.stable = self._candidate
            if self.stable != "none":
                events.append(GestureEvent(f"pose:{self.stable}", "enter", t))
        return events

    @property
    def held_for(self) -> float:
        return self._since


class PinchDetector:
    """Thumb-to-fingertip pinch: tap, double tap, and press-and-hold.

    A tap fires the moment the pinch opens rather than waiting out the
    double-click window; a quick second tap is reported with ``count=2`` so the
    OS aggregates it into a real double click. That keeps single clicks
    instant instead of adding 400ms of latency to every one of them.
    """

    def __init__(
        self,
        name: str = "pinch",
        on_below: float = 0.42,
        off_above: float = 0.58,
        tap_max_s: float = 0.40,
        double_gap_s: float = 0.42,
    ):
        self.name = name
        self.on_below = on_below
        self.off_above = off_above
        self.tap_max_s = tap_max_s
        self.double_gap_s = double_gap_s
        self.closed = False
        self.holding = False
        self._closed_at = 0.0
        self._last_tap = -10.0
        self._tap_streak = 0

    def reset(self) -> None:
        self.closed = self.holding = False
        self._tap_streak = 0

    def update(self, distance: float, t: float, eligible: bool = True) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        if not eligible:
            if self.holding:
                events.append(GestureEvent(f"{self.name}:hold", "exit", t))
            self.closed = self.holding = False
            return events

        if not self.closed and distance < self.on_below:
            self.closed = True
            self._closed_at = t
        elif self.closed and distance > self.off_above:
            self.closed = False
            duration = t - self._closed_at
            if self.holding:
                self.holding = False
                events.append(GestureEvent(f"{self.name}:hold", "exit", t))
            elif duration <= self.tap_max_s:
                if (t - self._last_tap) <= self.double_gap_s:
                    self._tap_streak = min(self._tap_streak + 1, 2)
                else:
                    self._tap_streak = 1
                self._last_tap = t
                events.append(GestureEvent(
                    f"{self.name}:tap", "fire", t,
                    {"count": self._tap_streak, "duration": duration},
                ))
        elif self.closed and not self.holding and (t - self._closed_at) > self.tap_max_s:
            self.holding = True
            events.append(GestureEvent(f"{self.name}:hold", "enter", t))
        return events
