"""Deliberate hand signs for the rest of the trackpad's gestures.

Each sign must be unmistakable, held still, and let go before it can fire
again. That is slower than a click on purpose: these open and rearrange
things, so a sign that fires by accident costs more than one that takes half
a second.
"""
from __future__ import annotations

import numpy as np

from ..vision import features as F
from ..vision.features import HandFeatures
from .gestures import GestureEvent

#: Trigger -> (what to do with the hand, short name).
SIGNS: dict[str, tuple[str, str]] = {
    "sign:palm_up": ("Hold your open hand still, then raise it and stop", "Open hand, raise"),
    "sign:palm_down": ("Hold your open hand still, then lower it and stop", "Open hand, lower"),
    "sign:gather": ("Bring all five fingertips of your open hand together and hold", "Gather fingertips"),
    "sign:burst": ("Hold your fingertips together, then spread your hand", "Spread fingertips"),
    "sign:thumb_left": ("Make a fist, point your thumb left and hold", "Thumb left"),
    "sign:thumb_right": ("Make a fist, point your thumb right and hold", "Thumb right"),
    "sign:thumb_up": ("Aim, then hold a thumbs up", "Thumbs up"),
    "sign:thumb_down": ("Aim, then hold a thumbs down", "Thumbs down"),
    "sign:pinky": ("Make a fist, raise only your little finger and hold", "Little finger up"),
    "sign:shaka": ("Thumb and little finger out, then twist your hand", "Thumb + little finger, twist"),
}

_SQUARE = np.array([1.0, 0.75])     # camera frames are 4:3


def _direction(feat: HandFeatures, base: int, tip: int) -> np.ndarray:
    v = (feat.raw[tip][:2] - feat.raw[base][:2]) * _SQUARE
    return v / max(float(np.linalg.norm(v)), 1e-6)


def palm_angle(feat: HandFeatures) -> float:
    """Which way the hand leans on screen, degrees, clockwise positive."""
    v = _direction(feat, F.WRIST, F.MIDDLE_MCP)
    return float(np.degrees(np.arctan2(v[0], -v[1])))


def is_open(feat: HandFeatures) -> bool:
    return bool(feat.curls[1:].max() < 0.20)


def is_gathered(feat: HandFeatures) -> bool:
    """All five fingertips meeting, with the fingers reaching out to do it."""
    tips = feat.canon[list(F.TIPS)]
    spread = float(np.linalg.norm(tips - tips.mean(axis=0), axis=1).max())
    reach = float(tips[1:, 1].mean())       # fingertips past the knuckles; a fist's are not
    return bool(spread < 0.34 and feat.pinch.max() < 0.55 and reach > 1.15
                and feat.curls[1:].max() < 0.75)


def read(feat: HandFeatures) -> str | None:
    """The held sign this hand shows, or None."""
    _, index, middle, ring, pinky = feat.curls
    thumb_out = -float(feat.canon[F.THUMB_TIP][0])
    if is_gathered(feat):
        return "gathered"
    if min(index, middle, ring) < 0.55:
        return None
    if pinky < 0.25:
        if thumb_out > 0.75 and feat.curls[0] < 0.45:
            return "sign:shaka"
        return "sign:pinky" if thumb_out < 0.45 else None
    if pinky < 0.55 or thumb_out < 0.75 or feat.curls[0] > 0.40:
        return None
    x, y = _direction(feat, F.THUMB_MCP, F.THUMB_TIP)
    if abs(x) > 0.88:
        return "sign:thumb_left" if x < 0 else "sign:thumb_right"
    if abs(y) > 0.88:
        return "sign:thumb_up" if y < 0 else "sign:thumb_down"
    return None                     # in between: do not guess


class SignDetector:
    HOLD_S = 0.45
    #: A held sign may flicker for this long without starting over.
    GAP_S = 0.10
    #: The hand must be out of every sign this long before the next one.
    RELEASE_S = 0.30
    #: Slower than this (palm lengths/s) is holding still.
    STILL = 1.2
    LIFT = 0.9                  # palm lengths an open hand travels up or down
    LIFT_S = 0.70
    STOP_S = 0.12
    BURST_S = 0.45

    def __init__(self):
        self.shape: str | None = None   # sign being held, for parking the cursor
        self._frames = 0                # in a row showing it
        self.twist = 0.0                # degrees the sign has turned this frame
        self.twisting = False
        self._since = 0.0
        self._seen = -10.0
        self._moving_at = -10.0
        self._last: tuple[float, float, float] | None = None
        self._spent = False             # fired; wait for the hand to let go
        self._clear_since: float | None = None
        self._open_at = -10.0
        self._from_open = False
        self._gathered_until = -10.0
        self._rest: tuple[float, float, float] | None = None    # (t, x, y) open hand at rest
        self._stop_since: float | None = None
        self._angle: float | None = None

    def reset(self) -> None:
        self.__init__()

    @property
    def holding(self) -> bool:
        return self.shape is not None and self._frames >= 2

    def update(self, feat: HandFeatures, t: float, blocked: bool = False,
               enabled=frozenset(SIGNS)) -> list[GestureEvent]:
        """``blocked`` while the hand is busy clicking, dragging or scrolling."""
        x, y = (float(v) for v in feat.palm_center[:2] * _SQUARE)
        palm = max(float(feat.scale), 1e-6)
        speed = 0.0
        if self._last is not None:
            lt, lx, ly = self._last
            speed = float(np.hypot(x - lx, y - ly)) / palm / max(t - lt, 1e-3)
        self._last = (t, x, y)
        if blocked:
            self.reset()
            return []
        now = read(feat)
        if now not in enabled and not (now == "gathered" and enabled & {"sign:gather", "sign:burst"}):
            now = None
        opened = is_open(feat)
        events = self._lift(opened, x, y, palm, speed, t)
        events += self._held(now, opened, speed, feat, t)
        if opened:
            self._open_at = t
        return events

    def _held(self, now, opened, speed, feat, t) -> list[GestureEvent]:
        self.twist = 0.0
        if now is None or now != self.shape:
            if self.shape is not None and t - self._seen <= self.GAP_S:
                return []
            was, spent = self.shape, self._spent
            self.shape, self._angle, self.twisting = None, None, False
            if was == "gathered" and not spent and self._seen - self._since >= self.HOLD_S / 2:
                self._gathered_until = self._seen + self.BURST_S
            if self._spent:
                self._clear_since = t if now is None and self._clear_since is None else self._clear_since
                if now is not None:
                    self._clear_since = None
                elif t - self._clear_since >= self.RELEASE_S:
                    self._spent, self._clear_since = False, None
            if now is None:
                if opened and t <= self._gathered_until:
                    self._gathered_until = -10.0
                    self._rest = None
                    return [GestureEvent("sign:burst", "fire", t)]
                return []
            self.shape, self._since, self._frames = now, t, 0
            self._from_open = now == "gathered" and t - self._open_at < 0.8
        self._seen = t
        self._frames += 1
        if self._spent and not self.twisting:
            return []
        if speed > self.STILL and not self.twisting:
            self._since = t
        if t - self._since < self.HOLD_S:
            return []
        if now == "sign:shaka":
            angle = palm_angle(feat)
            if self._angle is not None:
                self.twist = (angle - self._angle + 180.0) % 360.0 - 180.0
            self._angle, self.twisting = angle, True
            return []
        if now == "gathered":
            if not self._from_open:
                return []
            now = "sign:gather"
        self._spent, self._clear_since = True, None
        return [GestureEvent(now, "fire", t)]

    def _lift(self, opened, x, y, palm, speed, t) -> list[GestureEvent]:
        """An open hand that rests, moves straight up or down, and rests again."""
        if not opened:
            if t - self._open_at > self.GAP_S:
                self._rest = self._stop_since = None
            return []
        if speed > self.STILL:
            self._stop_since = None
            return []
        self._stop_since = t if self._stop_since is None else self._stop_since
        still = t - self._stop_since
        if self._rest is not None:
            rt, rx, ry = self._rest
            dx, dy = (x - rx) / palm, (y - ry) / palm
            if still >= self.STOP_S and self._stop_since - rt <= self.LIFT_S and abs(dy) >= self.LIFT \
                    and abs(dy) > 2.0 * abs(dx):
                self._rest = None
                self._stop_since = t + 0.6      # the way back is not another one
                return [GestureEvent("sign:palm_up" if dy < 0 else "sign:palm_down", "fire", t)]
        if still >= 0.30 or (self._rest is not None and still > 0.0
                             and np.hypot(x - self._rest[1], y - self._rest[2]) < 0.25 * palm):
            self._rest = (t, x, y)
        return []
