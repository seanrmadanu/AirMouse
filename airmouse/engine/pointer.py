"""Driving the cursor from a tracked hand."""
from __future__ import annotations

import numpy as np

from ..config import PointerSettings, GestureSettings
from ..control.cursor import Cursor
from ..control.screen import ScreenMapper
from ..control.targets import TargetSnap
from ..vision.features import HandFeatures, INDEX_TIP
from ..vision.filters import OneEuroFilter, StickyDeadzone

#: Clutch offset ceiling, as a fraction of the screen. A clutch across the full
#: active region legitimately needs an offset close to a whole screen width, so
#: anything tighter than 1.0 yanks the cursor at the moment a freeze is released.
MAX_OFFSET_FRACTION = 1.0


class PointerController:
    """Maps a hand onto the cursor, with clutching, precision and scroll modes.

    The offset is what makes freezing useful: while the cursor is frozen the
    hand keeps moving, so on release the mapping is re-anchored to wherever the
    hand now is instead of snapping the cursor across the screen. It is the
    same trick as lifting a mouse off the desk.
    """

    def __init__(self, settings: PointerSettings, gestures: GestureSettings,
                 mapper: ScreenMapper, cursor: Cursor):
        self.settings = settings
        self.gestures = gestures
        self.mapper = mapper
        self.cursor = cursor
        self.filter = OneEuroFilter(settings.smoothing_mincutoff, settings.smoothing_beta)
        self.deadzone = StickyDeadzone(
            settings.deadzone_px, settings.deadzone_min_px,
            settings.deadzone_slow_speed, settings.deadzone_fast_speed,
        )
        self.offset = np.zeros(2)
        self._committed: np.ndarray | None = None
        self.scroll_sent = False
        self._scroll_ref: np.ndarray | None = None
        self._scroll_residue = np.zeros(2)
        self._was_frozen = False
        self._pending_target: np.ndarray | None = None
        self.tracking = False
        self.snap = TargetSnap()

    # ---- lifecycle -------------------------------------------------------
    def reset(self) -> None:
        """Full reset, including the clutch offset.

        Distinct from `on_hand_lost`, which deliberately keeps the offset so a
        hand that briefly leaves the frame comes back to the same mapping. A
        reset happens when control is released, and carrying a large stale
        offset across that would put the cursor somewhere unexpected on re-arm.
        """
        self.snap.clear()
        self.filter.reset()
        self.deadzone.reset()
        self.offset[:] = 0
        self._committed = None
        self._scroll_ref = None
        self._scroll_residue[:] = 0
        self._pending_target = None
        self.tracking = False

    def recenter(self) -> None:
        """Drop the accumulated clutch offset."""
        self.offset[:] = 0
        self.snap.clear()
        self.filter.reset()
        self.deadzone.reset()
        self._committed = None

    def on_hand_lost(self) -> None:
        self.snap.clear()
        self.filter.reset()
        self.deadzone.reset()
        self._scroll_ref = None
        self.tracking = False

    # ---- helpers ---------------------------------------------------------
    def _anchor(self, feat: HandFeatures) -> np.ndarray:
        if self.settings.anchor == "index":
            p = feat.raw[INDEX_TIP]
        else:
            p = feat.palm_center
        return np.array([float(p[0]), float(p[1])])

    def _clamp_offset(self) -> None:
        w, h = self.mapper.size
        lim = np.array([w, h]) * MAX_OFFSET_FRACTION
        self.offset = np.clip(self.offset, -lim, lim)

    # ---- main update -----------------------------------------------------
    def update(
        self,
        feat: HandFeatures | None,
        t: float,
        dt: float,
        freeze: bool = False,
        scroll: bool = False,
        precision: bool = False,
        snapping: bool = True,
    ) -> None:
        self.scroll_sent = False
        if feat is None:
            self.on_hand_lost()
            self._was_frozen = freeze
            return

        # Two-finger scrolling follows whole-hand travel as the fingers extend.
        anchor = feat.palm_center[:2] if scroll else self._anchor(feat)
        mapped = self.mapper.to_screen(anchor[0], anchor[1])
        smooth = self.filter(mapped, t)

        if scroll:
            self.snap.clear()
            self._do_scroll(smooth, dt)
            self._reanchor_pending(smooth)
            return
        self._scroll_ref = None

        if freeze:
            self._reanchor_pending(smooth)
            self._was_frozen = True
            self.tracking = True
            return

        if self._was_frozen or self._committed is None:
            # Re-anchor so releasing a freeze does not teleport the cursor.
            self._reanchor(smooth)
            self._was_frozen = False

        gain = self.settings.pointer_gain
        if precision:
            gain *= self.settings.precision_factor
        if self._pending_target is not None:
            self.offset += (smooth - self._pending_target) * (gain - 1.0)

        self._pending_target = smooth
        self._clamp_offset()
        target = self.mapper.clamp(smooth + self.offset)
        # Discard overshoot so reversing at a screen edge responds immediately.
        self.offset = target - smooth
        pos = self.deadzone(target, dt)
        pos = self.mapper.clamp(pos)
        if snapping:
            # Keep the filtered aim independent of the displayed snap so the
            # user's hand can steer out of the attraction area.
            snap = self.snap.select((float(pos[0]), float(pos[1])))
            if snap is not None:
                pos = self.mapper.clamp(np.asarray(snap.center))
        else:
            self.snap.clear()
        self._committed = pos
        self.cursor.move_to(float(pos[0]), float(pos[1]))
        self.tracking = True

    def _reanchor(self, smooth: np.ndarray) -> None:
        current = self._committed
        if current is None:
            current = np.array(self.cursor.location())
        self.offset = current - smooth
        self._clamp_offset()
        self.deadzone.reset(current)
        self._pending_target = smooth

    def _reanchor_pending(self, smooth: np.ndarray) -> None:
        """Remember where the hand is so the next active frame re-anchors to it."""
        self._pending_target = smooth
        self._was_frozen = True

    # ---- scrolling -------------------------------------------------------
    def _do_scroll(self, smooth: np.ndarray, dt: float) -> None:
        if self._scroll_ref is None:
            self._scroll_ref = smooth.copy()
            self._scroll_residue[:] = 0
            return
        delta = smooth - self._scroll_ref
        self._scroll_ref = smooth.copy()
        w, h = self.mapper.size
        dead = self.gestures.scroll_deadzone * max(w, h)
        if abs(delta[0]) < dead:
            delta[0] = 0.0
        if abs(delta[1]) < dead:
            delta[1] = 0.0
        if not delta.any():
            return
        # Hand down should scroll content down, matching natural scrolling.
        # Direct manipulation: the content follows your hand, which is what
        # macOS natural scrolling already does for a trackpad swipe.
        sign = np.array([
            -1.0 if self.gestures.scroll_invert_x else 1.0,
            -1.0 if self.gestures.scroll_invert_y else 1.0,
        ])
        self._scroll_residue += delta * self.gestures.scroll_gain * sign
        step = np.trunc(self._scroll_residue)
        if step.any():
            self._scroll_residue -= step
            self.cursor.scroll(dx=float(step[0]), dy=float(step[1]))
            self.scroll_sent = True
