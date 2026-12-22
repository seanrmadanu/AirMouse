"""Signal smoothing for the pointer.

A plain low-pass filter forces a choice between a jittery cursor and a laggy
one. The One Euro filter adapts: heavy smoothing while the hand is nearly
still, light smoothing while it moves fast, so the cursor is steady at rest
and still keeps up during a flick.
"""
from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class _LowPass:
    def __init__(self) -> None:
        self.y: np.ndarray | None = None

    def __call__(self, x: np.ndarray, alpha: float) -> np.ndarray:
        self.y = x if self.y is None else alpha * x + (1.0 - alpha) * self.y
        return self.y

    def reset(self) -> None:
        self.y = None


class OneEuroFilter:
    """Adaptive low-pass filter over an N-dimensional signal."""

    def __init__(self, mincutoff: float = 1.0, beta: float = 0.007, dcutoff: float = 1.0):
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._prev: np.ndarray | None = None
        self._t: float | None = None

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()
        self._prev = None
        self._t = None

    def shift(self, by: np.ndarray) -> None:
        """Move the origin of the signal without it counting as movement."""
        if self._prev is not None:
            self._prev = self._prev + by
        if self._x.y is not None:
            self._x.y = self._x.y + by

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._t is None or self._prev is None:
            self._t, self._prev = t, x
            return self._x(x, 1.0)
        dt = max(t - self._t, 1e-4)
        self._t = t
        dx = (x - self._prev) / dt
        self._prev = x
        edx = self._dx(dx, _alpha(self.dcutoff, dt))
        cutoff = self.mincutoff + self.beta * float(np.linalg.norm(edx))
        return self._x(x, _alpha(cutoff, dt))


class Hysteresis:
    """Latching boolean with separate on/off thresholds.

    Used for pinch detection so a value hovering near the threshold cannot
    rattle the click on and off.
    """

    def __init__(self, on_below: float, off_above: float):
        if on_below >= off_above:
            raise ValueError("on_below must be smaller than off_above")
        self.on_below = on_below
        self.off_above = off_above
        self.state = False

    def update(self, value: float) -> bool:
        if self.state:
            if value > self.off_above:
                self.state = False
        elif value < self.on_below:
            self.state = True
        return self.state

    def reset(self) -> None:
        self.state = False


class StickyDeadzone:
    """Holds the cursor still at rest without adding lag once it starts moving.

    Smoothing alone cannot hide landmark jitter after it is amplified from
    normalised camera units up to screen pixels - not without lag you can feel.
    So the cursor is anchored and the anchor only gets dragged once the target
    escapes a radius, and that radius shrinks as the hand speeds up: wide and
    rock-steady while you are aiming, nearly zero once you are travelling.
    """

    def __init__(
        self,
        radius: float = 12.0,
        min_radius: float = 1.0,
        slow_speed: float = 60.0,
        fast_speed: float = 400.0,
    ):
        self.radius = radius
        self.min_radius = min_radius
        self.slow_speed = slow_speed
        self.fast_speed = fast_speed
        self.anchor: np.ndarray | None = None
        self._prev: np.ndarray | None = None
        self._speed = 0.0

    def reset(self, position: np.ndarray | None = None) -> None:
        self.anchor = None if position is None else np.asarray(position, dtype=np.float64).copy()
        self._prev = None
        self._speed = 0.0

    def current_radius(self) -> float:
        span = max(self.fast_speed - self.slow_speed, 1e-6)
        t = float(np.clip((self._speed - self.slow_speed) / span, 0.0, 1.0))
        return self.min_radius + (self.radius - self.min_radius) * (1.0 - t)

    def __call__(self, target: np.ndarray, dt: float = 1.0 / 30.0) -> np.ndarray:
        target = np.asarray(target, dtype=np.float64)
        if self._prev is not None:
            inst = float(np.linalg.norm(target - self._prev)) / max(dt, 1e-4)
            # Smoothed hard: landmark noise reads as speed, and a noise-inflated
            # estimate would shrink the radius exactly when it is needed most.
            self._speed = 0.85 * self._speed + 0.15 * inst
        self._prev = target.copy()

        if self.anchor is None:
            self.anchor = target.copy()
            return self.anchor
        delta = target - self.anchor
        dist = float(np.linalg.norm(delta))
        r = self.current_radius()
        if dist > r:
            self.anchor = target - delta * (r / dist)
        return self.anchor
