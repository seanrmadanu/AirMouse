"""Keep one hand in charge of the mouse when several are in view.

The detector labels hands Left or Right frame by frame, and gets it wrong when
the palm turns away or the fingers point down. Trusting the label alone makes
control jump between hands, so a hand that has been accepted is followed by
position, and the label only decides who gets accepted.
"""
from __future__ import annotations

import numpy as np

from . import features as F
from .features import HandFeatures

#: Furthest the palm travels between frames, as a fraction of the frame, before
#: a hand counts as a different one. Grows while the hand is out of sight.
JUMP = 0.22
#: How long a lost hand may come back near where it was, whatever its label.
MEMORY_S = 0.5
#: How long the followed hand must be labelled as the other one, with a
#: correctly labelled hand also in view, before control moves over.
WRONG_S = 0.6


class PrimaryHand:
    def __init__(self, side: str = "Right"):
        self.side = side
        self.ignored = False        # only the other hand is in view
        self.other: HandFeatures | None = None      # the hand not in charge
        self._at: np.ndarray | None = None
        self._seen = -10.0
        self._wrong_since: float | None = None

    def set_side(self, side: str) -> None:
        if side != self.side:
            self.side = side
            self._at = None
            self._wrong_since = None

    def pick(self, hands: list[HandFeatures], t: float) -> HandFeatures | None:
        self.ignored, self.other = False, None
        if self._at is not None and t - self._seen > MEMORY_S:
            self._at = None
            self._wrong_since = None
        if not hands:
            return None

        mine = [h for h in hands if h.handedness in (self.side, "Unknown")]
        chosen = None
        if self._at is not None:
            reach = JUMP * (1.0 + 2.0 * (t - self._seen))
            near = [(self._distance(h), h) for h in hands]
            near = [(d + (0.0 if any(h is m for m in mine) else 0.05), h) for d, h in near if d < reach]
            if near:
                chosen = min(near, key=lambda n: n[0])[1]
                others = [h for h in mine if h is not chosen]
                if any(chosen is h for h in mine) or not others:
                    self._wrong_since = None
                else:
                    self._wrong_since = t if self._wrong_since is None else self._wrong_since
                    if t - self._wrong_since >= WRONG_S:
                        chosen = None
                        mine = others
        if chosen is None:
            if not mine:
                self.ignored = True
                return None
            chosen = self._outermost(mine)
            self._wrong_since = None
        self.other = next((h for h in hands if h is not chosen), None)
        self._at = np.array(chosen.palm_center[:2], dtype=float)
        self._seen = t
        if chosen.handedness != self.side:
            # Same hand, mislabelled this frame: measure it as what it is.
            chosen = F.extract(chosen.raw, self.side, chosen.score)
        return chosen

    def _distance(self, hand: HandFeatures) -> float:
        return float(np.linalg.norm(np.asarray(hand.palm_center[:2]) - self._at))

    def _outermost(self, hands: list[HandFeatures]) -> HandFeatures:
        """In the mirrored view your right hand is on the right."""
        sign = 1.0 if self.side == "Right" else -1.0
        return max(hands, key=lambda h: sign * float(h.palm_center[0]))
