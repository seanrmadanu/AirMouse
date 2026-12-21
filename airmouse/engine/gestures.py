"""Turning per-frame detections into stable, discrete gesture events."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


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


class SwipeDetector:
    """A quick sideways wave of an open hand.

    Fires ``swipe:left`` or ``swipe:right`` once per wave, like a trackpad
    swipe between desktops. Feed it the fingertips, not the palm: a natural
    wave pivots at the wrist and barely moves the palm. Direction is as the
    user sees it in the mirrored preview.
    """

    #: Mid-wave the hand blurs and briefly stops looking open.
    GRACE_S = 0.15

    def __init__(self, distance: float = 1.3, window_s: float = 0.40, cooldown_s: float = 0.30):
        self.distance = distance        # palm lengths of sideways travel
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self._track: list[tuple[float, float, float, float]] = []   # (t, x, y, palm length)
        self._last_fire = -10.0
        self._active_at = -10.0
        # The hand's return stroke must not count as a swipe the other way, so
        # the next swipe waits until the hand pauses or closes.
        self._armed = True
        self._still_since: float | None = None

    def reset(self) -> None:
        self._track.clear()
        self._armed = True
        self._still_since = None

    def update(self, active: bool, x: float, y: float, scale: float, t: float) -> list[GestureEvent]:
        if active:
            self._active_at = t
        elif t - self._active_at > self.GRACE_S:
            self.reset()
            return []
        if self._track and t - self._track[-1][0] > self.GRACE_S:
            self._track.clear()     # tracking dropped out; not one movement
        self._track.append((t, x, y, max(scale, 1e-6)))
        while t - self._track[0][0] > self.window_s:
            self._track.pop(0)
        if len(self._track) < 2:
            return []
        # One palm length for the whole wave: it foreshortens as the hand turns.
        palm = float(np.median([p[3] for p in self._track]))
        (ta, xa, ya, _), (tb, xb, yb, _) = self._track[-2:]
        if float(np.hypot(xb - xa, yb - ya)) / palm / max(tb - ta, 1e-3) < 1.5:
            self._still_since = t if self._still_since is None else self._still_since
            if t - self._still_since >= 0.15:
                self._armed = True
        else:
            self._still_since = None
        if not active or not self._armed or t - self._last_fire < self.cooldown_s:
            return []
        # From the furthest point, so a pause or wind-up does not hide the wave.
        start = max(self._track, key=lambda p: abs(x - p[1]))
        dx, dy = (x - start[1]) / palm, (y - start[2]) / palm
        if abs(dx) >= self.distance and abs(dx) > 1.5 * abs(dy):
            self._last_fire = t
            self._armed = False
            self._still_since = None
            self._track.clear()
            return [GestureEvent("swipe:left" if dx < 0 else "swipe:right", "fire", t)]
        return []


class PinchDetector:
    """Thumb-to-fingertip pinch: tap, double tap, and press-and-hold.

    A tap fires the moment the pinch opens rather than waiting out the
    double-click window; a quick second tap is reported with ``count=2`` so the
    OS aggregates it into a real double click. That keeps single clicks
    instant instead of adding 400ms of latency to every one of them.

    Tap and drag are told apart by *movement*, not by duration. Pinching in the
    air is much slower than clicking a mouse - a deliberate tap easily runs past
    half a second - so a time limit tight enough to catch drags turns ordinary
    taps into drags. A drag is a pinch you move during; a tap is one you do not.
    A stationary pinch may arm a drag if the user configured a time limit.
    Over a snapped button, dragging requires sustained hand movement.
    """

    REOPEN = 0.09       # palm lengths of opening that release a tap early
    RECLOSE = 0.06      # and of closing needed to pinch again after that
    PART_S = 0.06       # it must last this long; one noisy frame is not a release

    def __init__(
        self,
        name: str = "pinch",
        on_below: float = 0.42,
        off_above: float = 0.58,
        tap_max_s: float = 0.0,
        double_gap_s: float = 0.42,
        drag_move: float = 0.40,
    ):
        self.name = name
        self.on_below = on_below
        self.off_above = off_above
        self.tap_max_s = tap_max_s
        self.double_gap_s = double_gap_s
        self.drag_move = drag_move
        self.closed = False
        self.holding = False
        self._closed_at = 0.0
        self._last_tap = -10.0
        self._tap_streak = 0
        self._drag_since: float | None = None
        self._part_since: float | None = None
        self._low = 0.0          # tightest gap since this pinch closed
        self._high: float | None = None   # widest gap since an early release
        self.last_duration = 0.0
        self.last_movement = 0.0

    @property
    def closed_at(self) -> float:
        return self._closed_at

    def reset(self) -> None:
        self.closed = self.holding = False
        self._tap_streak = 0
        self._high = None

    def cancel(self, t: float) -> list[GestureEvent]:
        events = [GestureEvent(f"{self.name}:hold", "exit", t)] if self.holding else []
        self.reset()
        return events

    def update(self, distance: float, t: float, eligible: bool = True,
               movement: float = 0.0, *, snapped: bool = False) -> list[GestureEvent]:
        """``movement`` is hand travel since this pinch closed, in palm lengths."""
        events: list[GestureEvent] = []
        # Give the pinch a small margin when the user has already selected a
        # button. Preserve the gap needed to recognize a clean release.
        close_at = self.on_below
        if snapped:
            close_at += max(0.0, min(0.02, self.off_above - close_at - 0.05))
        if self.closed:
            self._low = min(self._low, distance)
        elif self._high is not None:
            self._high = max(self._high, distance)
            if distance > self.off_above:
                self._high = None
        # Fingers often part only a little between clicks. A clear reopening
        # from the tightest point counts even below off_above; closing again
        # then takes an equally clear squeeze, so jitter cannot double-click.
        opening = (self.closed and not self.holding and distance > self.on_below
                   and distance - self._low >= self.REOPEN)
        if not opening:
            self._part_since = None
        elif self._part_since is None:
            self._part_since = t
        parted = opening and t - self._part_since >= self.PART_S
        squeezed = self._high is None or self._high - distance >= self.RECLOSE
        if not self.closed and eligible and distance < close_at and squeezed:
            self.closed = True
            self._low = distance
            self._high = None
            self._closed_at = t
            self._drag_since = None
        elif self.closed and (distance > self.off_above or parted):
            self.closed = False
            self._high = None if distance > self.off_above else distance
            duration = t - self._closed_at
            self.last_duration = duration
            self.last_movement = movement
            if self.holding:
                self.holding = False
                events.append(GestureEvent(f"{self.name}:hold", "exit", t))
            else:
                if (t - self._last_tap) <= self.double_gap_s:
                    self._tap_streak = min(self._tap_streak + 1, 2)
                else:
                    self._tap_streak = 1
                self._last_tap = t
                events.append(GestureEvent(
                    f"{self.name}:tap", "fire", t,
                    {"count": self._tap_streak, "duration": duration},
                ))
        elif self.closed and not self.holding:
            if not eligible:
                self._drag_since = None
                return events
            timed_hold = self.tap_max_s > 0 and t - self._closed_at > self.tap_max_s
            if snapped:
                if movement >= max(self.drag_move, 0.75):
                    if self._drag_since is None:
                        self._drag_since = t
                else:
                    self._drag_since = None
                start_drag = self._drag_since is not None and t - self._drag_since >= 0.10
            else:
                start_drag = movement >= self.drag_move or timed_hold
            if start_drag:
                self.holding = True
                events.append(GestureEvent(
                    f"{self.name}:hold", "enter", t,
                    {"movement": movement, "duration": t - self._closed_at},
                ))
        return events
