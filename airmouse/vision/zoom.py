"""Choose which part of the camera picture the hand detector looks at.

The detector shrinks whatever it is given to a small square before searching,
so a hand across the room disappears even though the camera sees it sharply.
Searching magnified parts of the picture finds it, and staying magnified keeps
it. A hand near the camera always uses the full picture, as before.
"""
from __future__ import annotations

import numpy as np

#: (x, y, size) as fractions of the frame; the full picture.
FULL = (0.0, 0.0, 1.0)
#: Magnify once the palm is shorter than ``below`` (share of frame height), and
#: go back once it is longer than ``above``.
LEVELS = ((1.0, 1.0, 0.0), (0.5, 0.060, 0.080), (1 / 3, 0.036, 0.048))
#: Look only where the hand was for this long before searching elsewhere, so a
#: blurred wave is not mistaken for a hand that left.
PATIENCE_S = 0.4
#: Follow the hand once it leaves this middle share of the magnified part.
KEEP = 0.60
#: A hand first seen magnified must be this convincing, this many times running.
SURE = 0.70
CONFIRM = 3


def _around(x: float, y: float, size: float) -> tuple[float, float, float]:
    return (float(np.clip(x - size / 2, 0.0, 1.0 - size)),
            float(np.clip(y - size / 2, 0.0, 1.0 - size)), size)


SEARCH = tuple(_around(x, y, 0.5) for y in (0.50, 0.30) for x in (0.50, 0.25, 0.75)) + tuple(
    _around(x, y, 1 / 3) for y in (0.45, 0.60) for x in (0.50, 0.30, 0.70))


class Zoom:
    def __init__(self) -> None:
        self.window = FULL
        self._seen = -10.0
        self._at: tuple[float, float] | None = None
        self._turn = 0
        self._sure = CONFIRM            # sightings in a row in this window
        self._trying = False

    def accept(self, score: float) -> bool:
        """Whether a hand found in the current window may be used yet."""
        if not self._trying or self.window == FULL:
            return True
        self._sure = self._sure + 1 if score >= SURE else 0
        return self._sure >= CONFIRM

    def hold(self) -> bool:
        """A possible hand is waiting for its second sighting."""
        return self._trying and self.window != FULL and self._sure > 0

    def update(self, center, palm: float, t: float) -> None:
        """Call once per frame with the hand in charge, or ``None`` for center."""
        if center is None:
            if t - self._seen < PATIENCE_S or self.hold():
                return
            self._trying, self._sure = True, 0
            # Every other look is at the full picture, where most hands are.
            self._turn += 1
            if self._turn % 2:
                self.window = FULL
                return
            spots = SEARCH
            if self._at is not None and t - self._seen < 3.0:
                spots = (_around(*self._at, 0.5), _around(*self._at, 1 / 3), *SEARCH)
            self.window = spots[self._turn // 2 % len(spots)]
            return
        self._seen, self._trying, self._turn = t, False, 0
        x, y = self._at = (float(center[0]), float(center[1]))
        size = self.window[2]
        level = min(range(len(LEVELS)), key=lambda i: abs(LEVELS[i][0] - size))
        while level + 1 < len(LEVELS) and palm < LEVELS[level + 1][1]:
            level += 1
        while level and palm > LEVELS[level][2]:
            level -= 1
        new = LEVELS[level][0]
        if new >= 1.0:
            self.window = FULL
            return
        left, top, _ = self.window
        margin = (1.0 - KEEP) / 2
        inside = (new == size and margin <= (x - left) / size <= 1 - margin
                  and margin <= (y - top) / size <= 1 - margin)
        if not inside:
            self.window = _around(x, y, new)
