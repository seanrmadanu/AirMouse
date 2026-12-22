"""Driving the cursor from a tracked hand."""
from __future__ import annotations

from collections import deque

import numpy as np

from ..config import PointerSettings, GestureSettings
from ..control.cursor import Cursor
from ..control.screen import ScreenMapper
from ..control.targets import SnapTarget, TargetSnap
from ..vision import features as F
from ..vision import poses as P
from ..vision.features import HandFeatures, anchor_point
from ..vision.filters import OneEuroFilter, StickyDeadzone

#: How much cursor history to keep for rewinding a click, in seconds.
HISTORY_S = 1.2
#: A one-frame jump of the aim longer than this, in palm lengths, is a misread.
SPIKE_PALMS = 0.8

# The area that follows the hand.
#: Palm length is judged over this long, from its longer readings: tilting the
#: hand makes it look shorter, never longer.
PALM_WINDOW_S = 1.5
#: The area keeps its size until the hand's size differs by this share...
RESIZE_AT = 0.15
#: ...then changes by at most this factor per second (as an exponent).
RESIZE_RATE = 1.0
#: Smallest and largest area, relative to the fitted one.
SIZE_RANGE = (0.16, 1.40)
#: After this long without a hand its distance is judged afresh.
PALM_FORGET_S = 1.0


class PointerController:
    """Maps a hand onto the cursor, with clutching, precision and scroll modes.

    The mapping is absolute at heart: the edges of the active region are the
    edges of the screen, so the whole screen is always within reach. On top of
    that, slow movements are scaled down (``fine_gain``) so small corrections
    near a button do not overshoot, and fast movements remove the drift this
    creates (``catch_up``), pulling the cursor back under the hand.

    While the cursor is frozen the hand keeps moving, so on release the mapping
    is re-anchored to wherever the hand now is instead of snapping the cursor
    across the screen. It is the same trick as lifting a mouse off the desk,
    and the next fast movement folds that offset back into the absolute map.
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
        self._virtual: np.ndarray | None = None   # unclamped-by-deadzone cursor aim
        self._hand_prev: np.ndarray | None = None
        self._speed = 0.0
        self._raw_prev: np.ndarray | None = None
        self._spiked = False
        self._aim_prev: np.ndarray | None = None
        self._aim_v = np.zeros(2)
        self._committed: np.ndarray | None = None
        self.scroll_sent = False
        self._scroll_ref: np.ndarray | None = None
        self._scroll_residue = np.zeros(2)
        self._was_frozen = False
        self.tracking = False
        self.snap = TargetSnap()
        self._recenter_next = False
        self._history: deque[tuple[float, np.ndarray, SnapTarget | None]] = deque()
        self._palms: deque[tuple[float, float]] = deque()
        self._area = 1.0                # size of the live area, relative to the fitted one
        self._resizing = False
        self._fitted: tuple | None = None

    # ---- lifecycle -------------------------------------------------------
    def reset(self) -> None:
        """Full reset, including any clutch offset."""
        self.snap.clear()
        self.filter.reset()
        self.deadzone.reset()
        self._virtual = None
        self._hand_prev = None
        self._speed = 0.0
        self._committed = None
        self._scroll_ref = None
        self._scroll_residue[:] = 0
        self._history.clear()
        self.tracking = False

    def recenter(self) -> None:
        """Put the cursor back under the hand's absolute position."""
        self.snap.clear()
        self.filter.reset()
        self.deadzone.reset()
        self._virtual = None
        self._hand_prev = None
        self._committed = None
        self._recenter_next = True

    def recenter_in_place(self) -> None:
        """The target area changed: carry on from where the cursor is."""
        self.snap.clear()
        self.filter.reset()
        self.deadzone.reset()
        self._virtual = self._hand_prev = self._raw_prev = self._committed = None
        self._history.clear()

    def on_hand_lost(self) -> None:
        self.snap.clear()
        self.filter.reset()
        self.deadzone.reset()
        self._scroll_ref = None
        self._hand_prev = None
        self._raw_prev = None
        self._was_frozen = True
        self._history.clear()
        self.tracking = False

    @property
    def offset(self) -> np.ndarray:
        """How far the cursor sits from the hand's absolute screen position."""
        if self._virtual is None or self._hand_prev is None:
            return np.zeros(2)
        return self._virtual - self.mapper.clamp(self._hand_prev)

    # ---- the area that follows the hand ----------------------------------
    def refit(self) -> None:
        """Start again from the saved region if it, or the choice to follow, changed."""
        s = self.settings
        wanted = (tuple(s.region), s.follow_hand, s.region_palm)
        if wanted != self._fitted:
            self._fitted = wanted
            self.mapper.region = list(s.region)
            self._area, self._resizing = 1.0, False
            self._palms.clear()
            self._was_frozen = True

    def _fit_size(self, feat: HandFeatures, anchor: np.ndarray, t: float, dt: float) -> None:
        """Match the area to how large the hand looks, without moving the cursor."""
        if self._palms and t - self._palms[-1][0] > PALM_FORGET_S:
            self._palms.clear()
        fresh = len(self._palms) < 8
        self._palms.append((t, float(feat.scale)))
        while t - self._palms[0][0] > PALM_WINDOW_S:
            self._palms.popleft()
        palm = float(np.percentile([p for _, p in self._palms], 80))
        want = float(np.clip(palm / max(self.settings.region_palm, 1e-3), *SIZE_RANGE))
        gap = float(np.log(want / self._area))
        if fresh:
            step = gap                  # a hand that just appeared
        else:
            self._resizing = abs(gap) > (0.02 if self._resizing else RESIZE_AT)
            step = float(np.clip(gap, -RESIZE_RATE * dt, RESIZE_RATE * dt)) if self._resizing else 0.0
        if step:
            self._area *= float(np.exp(step))
            x0, y0, x1, y1 = self.settings.region
            # Around the hand, so what it points at now stays put.
            self.mapper.resize((x1 - x0) * self._area, (y1 - y0) * self._area, anchor)

    def _slide(self, by: np.ndarray) -> None:
        """Slide the area under the hand; stored positions slide with it."""
        self.mapper.shift(by)
        self.filter.shift(by)
        if self._hand_prev is not None:
            self._hand_prev = self._hand_prev + by
        if self._raw_prev is not None:
            self._raw_prev = self._raw_prev + by

    def _center_on(self, target: np.ndarray, feat: HandFeatures) -> None:
        """Slide the area so the hand's place in it matches the cursor's.

        It must stay where the camera can see the hand; whatever is left over
        is made up by the next fast movement.
        """
        self._slide(target - self._hand_prev)
        x0, y0, x1, y1 = self.mapper.region
        w, h = self.mapper.size
        room = 0.5 * feat.scale         # a tilted finger aims past the hand itself
        back = np.zeros(2)
        for i, (lo, hi, size) in enumerate(((x0, x1, w), (y0, y1, h))):
            low, high = -room, 1.0 + room
            move = max(low - lo, 0.0) if hi - lo <= high - low and lo < low else min(high - hi, 0.0)
            back[i] = -move / max(hi - lo, 1e-6) * size
        if back.any():
            self._slide(back)

    # ---- click rewind ----------------------------------------------------
    def rewind(self, t: float, lookback_s: float | None = None) -> None:
        """Return the cursor to where it was just before a pinch began.

        Fingers closing for a pinch move the hand, and that motion arrives a
        frame or two before the pinch is recognised. Going back a short moment
        puts the click where the user was aiming, including the snapped button.
        """
        if not self._history:
            return
        if lookback_s is None:
            lookback_s = self.settings.freeze_on_click_ms / 1000.0
        if lookback_s <= 0:
            return
        cutoff = t - lookback_s
        chosen = self._history[0]
        for entry in self._history:
            if entry[0] <= cutoff:
                chosen = entry
            else:
                break
        _, pos, target = chosen
        pos = pos.copy()
        self.snap.selected = target
        self._committed = pos
        self._virtual = pos.copy()
        self.deadzone.reset(pos)
        self.cursor.move_to(float(pos[0]), float(pos[1]))

    # ---- helpers ---------------------------------------------------------
    def _anchor(self, feat: HandFeatures) -> np.ndarray:
        return anchor_point(feat, self.settings.anchor)

    def _gain(self, precision: bool) -> tuple[float, float]:
        """(gain, fastness) for the current hand speed."""
        s = self.settings
        span = max(s.full_speed - s.fine_speed, 1e-6)
        fast = float(np.clip((self._speed - s.fine_speed) / span, 0.0, 1.0))
        fast = fast * fast * (3.0 - 2.0 * fast)     # ease in and out, no sudden change of speed
        fine = float(np.clip(s.fine_gain, 0.05, 1.0))
        gain = fine + (1.0 - fine) * fast
        if precision:
            gain *= s.precision_factor
            fast = 0.0
        return gain, fast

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
            return

        # Two-finger scrolling follows whole-hand travel as the fingers extend.
        anchor = feat.palm_center[:2] if scroll else self._anchor(feat)
        follow = self.settings.follow_hand and not scroll
        if follow and not freeze and snapping:
            self._fit_size(feat, anchor, t, dt)
        mapped = self.mapper.to_screen(anchor[0], anchor[1], clip=False)
        smooth = self.filter(self._despike(mapped, feat), t)

        if scroll:
            self.snap.clear()
            if self.gestures.scroll_style == "point":
                self._point_scroll(feat, dt)
            else:
                self._do_scroll(self.mapper.clamp(smooth), dt)
            self._hold(smooth)
            return
        self._scroll_ref = None

        if freeze:
            self._hold(smooth)
            self.tracking = True
            return

        if self._was_frozen or self._virtual is None or self._hand_prev is None:
            self._reanchor(smooth)
            if follow:
                self._center_on(self._virtual, feat)
                smooth = self._hand_prev

        delta = smooth - self._hand_prev
        self._hand_prev = smooth
        inst = float(np.linalg.norm(delta)) / max(dt, 1e-4)
        self._speed = 0.55 * self._speed + 0.45 * inst
        gain, fast = self._gain(precision)
        virtual = self._virtual + delta * gain
        if follow:
            # Past the edge, the hand takes the area along, so turning back
            # moves the cursor at once and no edge is ever out of reach.
            past = self.mapper.clamp(smooth) - smooth
            if np.abs(past).max() > 1.0:
                self._slide(past)
                smooth = self._hand_prev
        if fast > 0:
            # Fast travel pulls the cursor back under the hand, so slow-motion
            # drift never leaves part of the screen out of reach.
            home = self.mapper.clamp(smooth)
            keep = max(0.0, 1.0 - self.settings.catch_up * fast * dt)
            virtual = home + (virtual - home) * keep
        virtual = self.mapper.clamp(virtual)
        self._virtual = virtual
        pos = self.mapper.clamp(self.deadzone(virtual, dt))
        if snapping:
            # The aim stays independent of the displayed snap so the user's
            # hand can steer out of the attraction area.
            snap = self.snap.select((float(pos[0]), float(pos[1])), self._heading(virtual, dt))
            if snap is not None:
                pos = self.mapper.clamp(np.asarray(snap.center))
        else:
            self.snap.clear()
        self._commit(pos, t)
        self.tracking = True

    def _despike(self, mapped: np.ndarray, feat: HandFeatures) -> np.ndarray:
        """Ignore a tracking jump until a second frame confirms it.

        No finger crosses most of a palm length and back in one frame; a
        misread frame does. A real flick is believed one frame later.
        """
        rx0, _, rx1, _ = self.mapper.region
        palm = feat.scale / max(rx1 - rx0, 1e-6) * self.mapper.size[0]
        last, self._raw_prev = self._raw_prev, mapped
        if last is None or self._spiked or self.settings.anchor != "finger":
            self._spiked = False
            return mapped
        if float(np.linalg.norm(mapped - last)) > SPIKE_PALMS * palm:
            self._spiked = True
            self._raw_prev = last
            return last
        return mapped

    def _heading(self, virtual: np.ndarray, dt: float) -> tuple[float, float]:
        """Smoothed aim velocity, for guessing which control it is going to."""
        if self._aim_prev is not None:
            self._aim_v = 0.6 * self._aim_v + 0.4 * (virtual - self._aim_prev) / max(dt, 1e-3)
        self._aim_prev = virtual.copy()
        return float(self._aim_v[0]), float(self._aim_v[1])

    def _commit(self, pos: np.ndarray, t: float) -> None:
        self._committed = pos
        self._history.append((t, pos.copy(), self.snap.selected))
        while self._history and t - self._history[0][0] > HISTORY_S:
            self._history.popleft()
        self.cursor.glide_to(float(pos[0]), float(pos[1]))

    def _reanchor(self, smooth: np.ndarray) -> None:
        if self._recenter_next:
            current = self.mapper.clamp(smooth)
            self._recenter_next = False
        else:
            current = self._committed
            if current is None:
                current = np.array(self.cursor.location(), dtype=float)
        self._virtual = self.mapper.clamp(np.asarray(current, dtype=float))
        self.deadzone.reset(self._virtual)
        self._hand_prev = smooth
        self._speed = 0.0
        self._aim_prev = None
        self._aim_v = np.zeros(2)
        self._was_frozen = False

    def _hold(self, smooth: np.ndarray) -> None:
        """Keep the cursor still; the next active frame re-anchors to the hand."""
        self._hand_prev = smooth
        self._was_frozen = True

    # ---- scrolling -------------------------------------------------------
    def scroll_rate(self, feat: HandFeatures) -> float:
        """Scroll speed from where two joined fingers point: + is up, - is down.

        The direction runs from the index and middle knuckles to their tips,
        corrected for the camera's aspect ratio. Fingers held level or aimed
        at the camera do not scroll; tilting them up or down scrolls that way,
        faster the steeper the tilt.
        """
        up = P.two_finger_rise(feat)
        start, full = float(np.clip(self.gestures.scroll_tilt, 0.05, 0.9)), 0.92
        if up < 0:
            # A wrist bends down less far than up, so down needs less tilt.
            start, full = start * 0.7, 0.75
        amount = float(np.clip((abs(up) - start) / (full - start), 0.0, 1.0))
        return float(np.sign(up)) * amount ** 1.5 * self.gestures.scroll_speed

    def keep_scrolling(self, feat: HandFeatures, dt: float) -> None:
        """Carry a scroll through a short gap in tracking."""
        self.scroll_sent = False
        if self.gestures.scroll_style == "point":
            self._point_scroll(feat, dt)

    def _point_scroll(self, feat: HandFeatures, dt: float) -> None:
        rate = self.scroll_rate(feat)
        if rate == 0.0:
            self._scroll_residue[:] = 0
            return
        # Positive wheel delta shows content further up the page.
        sign = -1.0 if self.gestures.scroll_invert_y else 1.0
        self._scroll_residue[1] += rate * sign * min(dt, 0.1)
        step = float(np.trunc(self._scroll_residue[1]))
        if step:
            self._scroll_residue[1] -= step
            self.cursor.scroll(dy=step)
            self.scroll_sent = True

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
