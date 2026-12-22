"""The control loop: hand features in, cursor and keyboard actions out."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..config import Settings
from ..control.cursor import LEFT, Cursor
from ..control.keyboard import Keyboard
from ..control.screen import ScreenMapper
from ..control.targets import Point, SnapTarget
from ..vision import poses as P
from ..vision.features import HandFeatures
from ..vision.library import PoseLibrary
from .actions import Action, ActionRunner
from .bindings import BindingStore
from .gestures import GestureEvent, PinchDetector, PoseStabilizer, SwipeDetector
from .pointer import PointerController
from .sequences import SequenceMatcher, SequenceRecorder
from .shapes import SignDetector

#: Which fingertip each pinch channel watches.
PINCH_CHANNELS = {"pinch": 1, "pinch2": 2, "pinch3": 3}
#: Pinches that click: the cursor holds still while one of them is closed.
CLICK_CHANNELS = ("pinch", "pinch2")
#: A finger straighter than this is deliberately open. Recorded waves measured
#: 0.05-0.17; the relaxed fingers of a pointing hand 0.2-0.45. The looser pose
#: rules call both "open palm", which must not stop the cursor.
OPEN_HAND_CURL = 0.20
#: Once the hand is open the cursor stays put for the whole wave. Blurred frames
#: look like a bent or pointing hand, so it takes this many clearly pointing
#: frames in a row, or this long loosely pointing, to move it again. Until then
#: nothing clicks, drags or runs: a hand relaxing between swipes looks like a pinch.
WAVE_POINT_FRAMES = 4
WAVE_RELEASE_S = 0.5
#: A hand that never points again gets its clicks back after this long.
WAVE_GIVE_UP_S = 2.0
#: Inside AirMouse's own window the hand works without taking control. It joins
#: in only once it clearly points, and steps aside while the trackpad is in use.
LOCAL_POINT_FRAMES = 4
LOCAL_LOST_S = 1.0
LOCAL_YIELD_S = 1.2
WAVE_LOST_S = 1.0
#: Opening the hand drags the fingertip along; the cursor goes back this far.
WAVE_REWIND_S = 0.25
#: A window grip needs both pinches to close within this long of each other,
#: so a relaxed middle finger drifting toward the thumb cannot cancel a click.
WINDOW_GRIP_WINDOW_S = 0.25
#: Right click with the ring finger and pinky folded. The thumb also rests on
#: the middle finger while merely pointing, so there it takes a quick tap: the
#: thumb clearly away, then touching, then away again.
RIGHT_TAP_OPEN = 0.50       # palm lengths that count as clearly away
RIGHT_TAP_FRESH_S = 0.35    # how recently it must have been away
RIGHT_TAP_MAX_S = 0.60      # touching longer than this is resting
#: The middle finger meets the thumb less squarely than the index does.
RIGHT_CLICK_MARGIN = 0.04
#: Two fingers scroll only when held together. Recorded joined fingers measured
#: 0.24-0.42 palm lengths apart; a V sign is wider and just parks the cursor.
SCROLL_JOIN = 0.45
SCROLL_PART = 0.55
SCROLL_DELAY_S = 0.20
#: Fingers pointed down hide the rest of the hand, so its shape reads badly and
#: the hand drops out for a few frames. A scroll rides through gaps this long.
SCROLL_GRACE_S = 0.25
#: Turning the hand over between scrolling up and down passes through shapes
#: that read as a pinch or a fist. After a scroll nothing clicks and the cursor
#: stays put until the index finger has clearly pointed again for this many
#: frames, or the hand has been out of view for a while.
SCROLL_REARM_FRAMES = 4
SCROLL_REARM_LOST_S = 1.0
#: How long after scrolling a flipped hand is still read as scrolling.
SCROLL_FLIP_S = 1.2
#: Below this palm length (in image units) the hand is far away and its tracking noisy, so
#: a pinch must show in two frames running before it counts.
FAR_HAND = 0.11

#: Zoom: both hands pinch, and the distance between them does the zooming.
#: +1 enlarges as the hands move apart; -1 is the other way round.
ZOOM_DIRECTION = 1
#: Moving the hands from touching to a full frame width apart zooms by e^2.2, 9x.
ZOOM_GAIN = 2.2
#: Fast hands blur and their pinches read loose, so they hold on until this gap.
ZOOM_HOLD_GAP = 0.65
ZOOM_GRACE_S = 0.25
#: One hand pinches a little before the other. With the other hand up and its
#: fingers this close to pinching, the first one waits this long to drag.
ZOOM_NEAR_GAP = 0.90
ZOOM_WAIT_S = 0.40


@dataclass
class WindowGrip:
    origin: np.ndarray
    point: Point
    lookup: Future[bool] | None = None
    requested_at: float = 0.0


@dataclass
class EngineStatus:
    tracking: bool = False
    pose: str = "none"
    pose_label: str = ""
    confidence: float = 0.0
    source: str = "builtin"
    handedness: str = ""
    modes: tuple[str, ...] = ()
    control_enabled: bool = False
    pinch_distance: float = 1.0
    pinch_display_distance: float = 1.0
    recent: tuple[str, ...] = ()
    sequence_progress: tuple[str, ...] = ()
    events: tuple[str, ...] = ()
    landmarks: np.ndarray | None = None
    features: HandFeatures | None = None
    pinch_pending: bool = False
    window_pending: bool = False
    open_hand: bool = False
    two_fingers: bool = False
    scrolling: bool = False
    scroll_lock: bool = False
    snap_target: SnapTarget | None = None
    note: str = ""

    @property
    def control_state(self):
        if not self.control_enabled:
            return "Watching"
        if not self.tracking:
            return "Waiting for hand"
        for mode, label in (("window_drag", "Moving window"), ("drag", "Dragging"),
                            ("zoom", "Zooming"), ("rotate", "Rotating"),
                            ("freeze", "Cursor parked"), ("precision", "Precision pointing")):
            if mode in self.modes:
                return label
        if self.two_fingers:
            return "Scrolling" if self.scrolling else "Cursor held: join fingers to scroll"
        if self.scroll_lock:
            return "Scroll paused: point to move"
        if self.open_hand:
            return "Open hand: wave to switch"
        if self.window_pending:
            return "Window grip held"
        return "Pinch held" if self.pinch_pending else "Pointing"


class Engine:
    """Stateful gesture interpreter. Feed it one hand per frame."""

    def __init__(
        self,
        settings: Settings,
        library: PoseLibrary,
        bindings: BindingStore,
        cursor: Cursor,
        keyboard: Keyboard,
        mapper: ScreenMapper | None = None,
    ):
        self.settings = settings
        self.library = library
        self.bindings = bindings
        self.cursor = cursor
        self.keyboard = keyboard
        self.mapper = mapper or ScreenMapper(settings.pointer.region)
        self.pointer = PointerController(settings.pointer, settings.gestures, self.mapper, cursor)
        self.runner = ActionRunner(cursor, keyboard, hooks={
            "recenter": self.pointer.recenter,
            "toggle_control": self.toggle_control,
        }, dry_run=cursor.dry_run)

        g = settings.gestures
        self.stabilizer = PoseStabilizer(g.pose_hold_ms / 1000.0)
        self.pinches = {
            name: PinchDetector(name, g.pinch_on, g.pinch_off,
                                g.click_max_ms / 1000.0, g.double_click_ms / 1000.0,
                                g.drag_move_hand)
            for name in PINCH_CHANNELS
        }
        #: Where the palm sat when each pinch closed, to measure drag intent.
        self._pinch_origin = {name: np.zeros(2) for name in PINCH_CHANNELS}
        self._loosen_right_click()
        self.swipe = SwipeDetector()
        self.signs = SignDetector()
        self._zoom_gap: float | None = None     # distance between two pinching hands
        self._zoom_at = -10.0
        self._zoom_frames = 0
        self._zoom_lock = False         # zoomed, and the hand has not let go since
        self._zoom_open = 0
        self._sign_was = False
        self.sequences = SequenceMatcher(g.sequence_step_ms / 1000.0, g.sequence_window_ms / 1000.0)
        self.recorder: SequenceRecorder | None = None

        self.window_title_bar: Callable[[Point], Future[bool]] | None = None
        self._window_grip: WindowGrip | None = None
        self._gap_prev: float | None = None
        self._gap_speed = 0.0
        self._thumb_away_at = -10.0     # thumb last clearly off the middle finger
        self._right_near = 0            # frames in a row the thumb is at the middle finger
        self._right_tap = False         # pinch2 closed in a pointing hand
        self._two_up = False
        self._two_ok_at = -10.0
        self._parted_since: float | None = None
        self._thumb_far = 0             # frames the thumb has been clear of the middle finger
        self._down = False              # two fingers pointed at the floor
        self._scroll_feat: HandFeatures | None = None   # last hand that was scrolling
        self._scrolled_at = -10.0
        self._scroll_lock = False       # scrolled, and not clearly pointing since
        self._rearm = 0
        self._seen_at = -10.0
        self.swipes = 0                 # desktop swipes made, for the UI to notice
        self._open_frames = 0           # frames in a row the hand is open
        self._wave_hold = False         # cursor parked while waving between desktops
        self._wave_shut_s = 0.0         # time in view without looking open
        self._wave_loose_s = 0.0        # time loosely pointing
        self._wave_point = 0            # frames in a row clearly pointing again
        self._left_near = 0             # frames in a row the thumb is at the index
        self._joined_since: float | None = None
        self._window_wait_open = False
        self.active_modes: dict[str, str] = {}      # mode -> binding id
        self.recent_actions: list[str] = []
        self._last_t: float | None = None
        self.status = EngineStatus()
        self._stable_match = P.PoseMatch("none", 0)
        #: Set by the UI: the (x0, y0, x1, y1) the hand may work in without
        #: control being taken, or None.
        self.local_window: tuple[float, float, float, float] | None = None
        self.local = False              # that is what is happening now
        self._local_bounds: tuple | None = None
        self._local_point = 0
        self._yield_until = -10.0
        self._feedback = ""
        self._feedback_until = 0.0

    # ---- control gate ----------------------------------------------------
    @property
    def control_enabled(self) -> bool:
        return self.settings.control_enabled or self.local

    def set_control(self, on: bool) -> None:
        if on == self.settings.control_enabled:
            return
        self._leave_local()
        self.settings.control_enabled = on
        if not on:
            self._release_everything()

    def _leave_local(self) -> None:
        if self.local:
            self.local = False
            self._release_everything()
        if self._local_bounds is not None:
            self._local_bounds = None
            self.pointer.snap.own_window = False
            self.mapper.refresh()
        self._local_point = 0

    def _update_local(self, feat: HandFeatures | None, t: float) -> None:
        """Decide whether the hand works inside AirMouse's window this frame."""
        window = self.local_window
        if self.settings.control_enabled or window is None or t - self._seen_at > LOCAL_LOST_S:
            if self.local or self._local_bounds is not None:
                self._leave_local()
            return
        if self.local and self.cursor.moved_by_user():
            self._leave_local()
            self._yield_until = t + LOCAL_YIELD_S
        if t < self._yield_until:
            if self.cursor.moved_by_user():
                self._yield_until = t + LOCAL_YIELD_S
            self.cursor.adopt()
            return
        if not self.local:
            pointing = feat is not None and P.index_pointing(feat)
            self._local_point = self._local_point + 1 if pointing else 0
            if self._local_point < LOCAL_POINT_FRAMES:
                return
            self.cursor.adopt()
            self.pointer.reset()
            self.local = True
        if window != self._local_bounds:
            self._local_bounds = window
            self.mapper.bounds = window
            self.pointer.snap.own_window = True
            self.pointer.recenter_in_place()

    def toggle_control(self) -> None:
        self.set_control(not self.settings.control_enabled)

    def _release_everything(self) -> None:
        """Never leave a mouse button stuck down or a mode latched."""
        self._drop_window()
        if "drag" in self.active_modes:
            self.cursor.drag_end(LEFT)
            self._announce("Button released")
        self.runner.trackpad.end()
        self.signs.reset()
        self._zoom_gap, self._zoom_lock, self._zoom_frames = None, False, 0
        self.cursor.release_all()
        self.active_modes.clear()
        self._scroll_lock = False
        self._wave_hold, self._open_frames = False, 0
        self._scrolled_at = -10.0
        for detector in self.pinches.values():
            detector.reset()
        self.pointer.reset()

    def reload_settings(self) -> None:
        g = self.settings.gestures
        self.stabilizer.hold_s = g.pose_hold_ms / 1000.0
        for pd in self.pinches.values():
            pd.on_below, pd.off_above = g.pinch_on, g.pinch_off
            pd.tap_max_s = g.click_max_ms / 1000.0
            pd.double_gap_s = g.double_click_ms / 1000.0
            pd.drag_move = g.drag_move_hand
        self._loosen_right_click()
        self.sequences.step_s = g.sequence_step_ms / 1000.0
        self.sequences.window_s = g.sequence_window_ms / 1000.0
        self.pointer.refit()
        if self._local_bounds is None:
            self.mapper.refresh()
        p = self.settings.pointer
        self.pointer.filter.mincutoff = p.smoothing_mincutoff
        self.pointer.filter.beta = p.smoothing_beta
        self.pointer.deadzone.radius = p.deadzone_px
        self.pointer.deadzone.min_radius = p.deadzone_min_px

    def _loosen_right_click(self) -> None:
        det = self.pinches["pinch2"]
        det.on_below += RIGHT_CLICK_MARGIN
        det.off_above += RIGHT_CLICK_MARGIN

    # ---- recording -------------------------------------------------------
    def start_sequence_recording(self) -> None:
        self.recorder = SequenceRecorder(self.settings.gestures.sequence_step_ms / 1000.0)

    def stop_sequence_recording(self) -> tuple[str, ...]:
        poses = tuple(self.recorder.poses) if self.recorder else ()
        self.recorder = None
        return poses

    # ---- classification --------------------------------------------------
    def classify(self, feat: HandFeatures) -> P.PoseMatch:
        custom = self.library.match(feat, self.settings.gestures.custom_pose_threshold)
        if custom is not None:
            return P.PoseMatch(custom[0], custom[1], source="custom")
        return P.classify(feat, self.settings.gestures.pinch_on)

    # ---- main step -------------------------------------------------------
    def _bound(self, key: str) -> bool:
        return bool(self.bindings.for_key(key))

    def _update_zoom(self, feat: HandFeatures | None, other: HandFeatures | None, t: float) -> bool:
        """Two pinching hands zoom. True while they have the mouse hand busy."""
        if not self.settings.control_enabled or not self._bound("zoom:hands"):
            if self._zoom_gap is not None:
                self.runner.trackpad.end()
            self._zoom_gap, self._zoom_lock, self._zoom_frames = None, False, 0
            return False
        zooming = self._zoom_gap is not None
        limit = ZOOM_HOLD_GAP if zooming else self.pinches["pinch"].on_below
        both = feat is not None and other is not None and all(
            h.pinch[0] < limit and P.pinch_eligible(h, 1) for h in (feat, other))
        if both:
            a, b = (h.raw[[4, 8], :2].mean(axis=0) for h in (feat, other))
            gap = float(np.hypot(a[0] - b[0], (a[1] - b[1]) * 0.75))
            self._zoom_frames += 1
            if not zooming and self._zoom_frames >= 2:
                if self.active_modes.keys() & {"drag", "window_drag"}:
                    self._release_everything()
                self._zoom_lock, self._zoom_open = True, 0
                self._zoom_gap = gap
                self._announce("Zoom")
            elif zooming:
                gap = 0.4 * self._zoom_gap + 0.6 * gap      # steadies tracking jitter
                change = ZOOM_DIRECTION * ZOOM_GAIN * (gap - self._zoom_gap)
                if abs(change) > 0.004:
                    self.runner.trackpad.zoom(float(np.exp(change)) - 1.0)
                    self._zoom_gap = gap
            self._zoom_at = t
        elif zooming and t - self._zoom_at > ZOOM_GRACE_S:
            self._zoom_gap, self._zoom_frames = None, 0
            self.runner.trackpad.end()
        elif not zooming:
            self._zoom_frames = 0
        if self._zoom_lock and self._zoom_gap is None and feat is not None:
            # One hand always lets go first; the other must not click then.
            apart = feat.pinch[0] > self.pinches["pinch"].off_above
            self._zoom_open = self._zoom_open + 1 if apart else 0
            if self._zoom_open >= 3:
                self._zoom_lock = False
        return self._zoom_lock

    def _update_signs(self, feat: HandFeatures, t: float, busy: bool) -> list[GestureEvent]:
        """The held signs that stand in for the rest of the trackpad."""
        busy = (busy or not self.settings.control_enabled or self._down or self._scroll_feat is not None
                or bool(self.active_modes.keys() & {"drag", "window_drag", "scroll"}))
        enabled = {b.trigger.key for b in self.bindings
                   if b.enabled and b.trigger.key.startswith("sign:")}
        events = self.signs.update(feat, t, busy, enabled)
        if self.signs.holding and not self._sign_was:
            # Folding the hand into the sign dragged the cursor along.
            self.pointer.rewind(t, 0.40)
        self._sign_was = self.signs.holding
        if self.signs.twisting:
            self.runner.trackpad.rotate(-self.signs.twist)
        elif self._zoom_gap is None:
            self.runner.trackpad.end()
        return events

    def process(self, feat: HandFeatures | None, t: float,
                other: HandFeatures | None = None) -> EngineStatus:
        """``other`` is the second hand in view. It only ever takes part in zooming."""
        dt = 1.0 / 30.0 if self._last_t is None else max(t - self._last_t, 1e-4)
        self._last_t = t
        self._update_local(feat, t)
        if feat is not None:
            if t - self._seen_at > WAVE_LOST_S:
                self._wave_hold = False
            self._seen_at = t
        events: list[GestureEvent] = []
        zooming = self._update_zoom(feat, other, t)

        if feat is None and self._scroll_feat is not None:
            if self.control_enabled and t - self._two_ok_at <= SCROLL_GRACE_S:
                self.pointer.keep_scrolling(self._scroll_feat, dt)
                return self.status
            self._scroll_feat = None

        if feat is None:
            self._gap_prev = None
            self._two_up = self._down = False
            self._right_near = self._thumb_far = self._left_near = self._rearm = 0
            if t - self._seen_at > SCROLL_REARM_LOST_S:
                self._scroll_lock = False
            self._joined_since = None
            self._open_frames = self._wave_point = 0
            self._drop_window()
            self.signs.reset()
            self._sign_was = False
            if self._zoom_gap is None:
                self.runner.trackpad.end()
                if t - self._seen_at > WAVE_LOST_S:
                    self._zoom_lock = False
            self.stabilizer.reset()
            self._stable_match = P.PoseMatch("none", 0)
            for detector in self.pinches.values():
                events += detector.cancel(t)
            self._dispatch(events, t)
            self.pointer.update(None, t, dt)
            if self.active_modes:
                self._exit_all_modes(t)
            self.status = EngineStatus(
                tracking=False, control_enabled=self.control_enabled,
                note=self._feedback if t < self._feedback_until else "",
                recent=tuple(self.recent_actions[-6:]),
                sequence_progress=tuple(self.sequences.recent[-4:]),
            )
            return self.status

        match = self.classify(feat)
        waving = self._update_wave_hold(feat, t, dt)
        # A shape the user recorded wins over a built-in sign that looks like it.
        signs = self._update_signs(feat, t, zooming or match.source == "custom")
        waving = waving or zooming or self.signs.holding
        events += self.stabilizer.update(match.name, t)
        if waving:
            # Poses seen mid-wave are the hand opening, closing or blurring.
            events = [e for e in events if e.kind != "enter"]

        # Measured in the camera's own units and divided by palm length, so the
        # threshold means the same thing near or far from the lens - and is not
        # swamped by the ~2600x amplification of the screen mapping.
        anchor = np.array([float(feat.palm_center[0]), float(feat.palm_center[1])])
        hand = max(float(feat.scale), 1e-6)
        was_dragging = bool({"drag", "window_drag"} & self.active_modes.keys())
        right_ok = self._right_click_eligible(feat, t)
        # Fingers pointed down look like pinches and open hands; they only scroll.
        self._down = not was_dragging and P.two_fingers_down(
            feat, self._down, self._scroll_lock and t - self._scrolled_at < SCROLL_FLIP_S)
        self._update_scroll_lock(feat)
        if self._down or self._scroll_lock or waving:
            self._drop_window()
        window_gesture = not (self._down or self._scroll_lock or waving) and self._window_gesture(feat, anchor, hand, t)
        if window_gesture:
            # Let previous modes exit while reserving this grip for moving a window.
            events = [event for event in events if event.kind == "exit"]
            self.sequences.reset()
        else:
            if right_ok:
                events += self._favour_right_click(feat, t)
            for name, finger in PINCH_CHANNELS.items():
                eligible = P.pinch_eligible(feat, finger)
                if name == "pinch2":
                    eligible = right_ok
                elif name == "pinch" and right_ok and self._middle_nearer(feat):
                    eligible = False
                if name in CLICK_CHANNELS and any(
                        self.pinches[c].closed for c in CLICK_CHANNELS if c != name):
                    # One click at a time: a finger drifting toward the thumb
                    # during another pinch must not add a second click.
                    eligible = False
                det = self.pinches[name]
                if self._down or self._scroll_lock or waving:
                    events += det.cancel(t)
                if (name == "pinch2" and det.closed and P.index_pointing(feat)
                        and t - det.closed_at > RIGHT_TAP_MAX_S):
                    # A thumb resting on the middle finger, not a right click.
                    # Let go without clicking or the cursor would stay held.
                    events += det.cancel(t)
                if name == "pinch" and hand < FAR_HAND and self._left_near < 2:
                    eligible = False
                if self._down or self._scroll_lock or waving or self._scroll_feat is not None:
                    eligible = False        # a passing thumb is not a click
                if (name == "pinch" and det.closed and not det.holding and other is not None
                        and self._bound("zoom:hands") and t - det.closed_at < ZOOM_WAIT_S
                        and other.pinch[0] < ZOOM_NEAR_GAP):
                    eligible = False        # the other hand may be about to join in
                was_closed = det.closed
                if not det.closed:
                    self._pinch_origin[name] = anchor
                moved = float(np.linalg.norm(anchor - self._pinch_origin[name])) / hand
                fired = det.update(
                    float(feat.pinch[finger - 1]), t, eligible, moved,
                    snapped=name == "pinch" and self.pointer.snap.selected is not None,
                )
                events += fired
                if name == "pinch2":
                    if det.closed and not was_closed:
                        self._right_tap = P.index_pointing(feat)
                    elif (self._right_tap and self.control_enabled
                            and any(e.name == "pinch2:tap" for e in fired)):
                        # The cursor stayed live during the tap; click where
                        # the user was aiming when it began.
                        self.pointer.rewind(t, t - det.closed_at + 0.15)
                if (det.closed and not was_closed and name in CLICK_CHANNELS
                        and not (name == "pinch2" and self._right_tap)
                        and self.control_enabled and not self.active_modes.keys() & {"drag", "scroll"}):
                    # Put the click back where the user aimed before the
                    # fingers started closing.
                    self.pointer.rewind(t)

            # An open hand waved sideways switches desktops, like the trackpad.
            tips = feat.raw[[8, 12, 16, 20], :2].mean(axis=0)
            events += self.swipe.update(
                not self.local and not zooming and self._open_hand(feat) and not self._down and self._scroll_feat is None, float(tips[0]) * 4 / 3, float(tips[1]), hand, t)

            if self.control_enabled:
                self.swipes += sum(ev.name.startswith("swipe:") for ev in events)
            for ev in events:
                if ev.kind == "enter" and ev.name.startswith("pose:"):
                    self.sequences.on_pose_enter(ev.name.split(":", 1)[1], t)
            for ident in self.sequences.update(self.bindings.sequence_specs(), t):
                events.append(GestureEvent(f"seq:{ident}", "fire", t))

        if self.recorder is not None:
            self.recorder.update(self.stabilizer.stable, t)

        events += signs
        self._dispatch(events, t)

        if match.name == self.stabilizer.stable:
            self._stable_match = match
        stable = self._stable_match
        modes = set(self.active_modes) if self.control_enabled else set()
        dragging = "drag" in modes or "window_drag" in modes
        if window_gesture:
            modes = {"window_drag"} if dragging else set()
        elif dragging:
            modes = {"drag"}
        closing = self._pinch_closing(feat, dt)
        two_up, scrolling = self._two_fingers(feat, t, dragging or window_gesture)
        if self.settings.gestures.scroll_style != "point":
            scrolling = "scroll" in modes
        self._scroll_feat = feat if scrolling and self.control_enabled else None
        if self._scroll_feat is not None and self.settings.gestures.scroll_style == "point":
            self._scroll_lock, self._rearm, self._scrolled_at = True, 0, t
        if self.control_enabled:
            self.pointer.update(
                feat, t, dt,
                freeze=not dragging and ("freeze" in modes or self._window_grip is not None
                                         or closing or waving or two_up
                                         or self._scroll_lock
                                         or self.pinches["pinch"].closed
                                         or (self.pinches["pinch2"].closed and not self._right_tap)),
                scroll=scrolling,
                precision="precision" in modes,
                snapping=not dragging and not was_dragging,
            )
            if self.pointer.scroll_sent:
                self._announce("Scroll sent")
        else:
            self.pointer.on_hand_lost()

        if self._zoom_gap is not None:
            modes.add("zoom")
        elif self.signs.twisting:
            modes.add("rotate")
        pinch_distance = float(feat.pinch[0])
        self._gap_prev = pinch_distance
        self.status = EngineStatus(
            tracking=True, pose=stable.name, pose_label=stable.label if stable.name != "none" else "",
            confidence=stable.confidence, source=stable.source,
            handedness=feat.handedness, modes=tuple(sorted(modes)),
            control_enabled=self.control_enabled,
            pinch_distance=pinch_distance,
            pinch_display_distance=self.settings.gestures.display_pinch_distance(pinch_distance),
            pinch_pending=self.pinches["pinch"].closed,
            window_pending=self._window_grip is not None,
            open_hand=self._open_hand(feat),
            two_fingers=two_up or scrolling,
            scrolling=scrolling,
            scroll_lock=self._scroll_lock,
            snap_target=self.pointer.snap.selected,
            recent=tuple(self.recent_actions[-6:]),
            sequence_progress=tuple(self.sequences.recent[-4:]),
            events=tuple(f"{e.name}/{e.kind}" for e in events),
            landmarks=feat.raw, features=feat,
            note=self._feedback if t < self._feedback_until else "",
        )
        return self.status

    def _update_wave_hold(self, feat: HandFeatures, t: float, dt: float) -> bool:
        """True while an open-hand wave holds the cursor and blocks clicks."""
        is_open = self._open_hand(feat)
        self._open_frames = self._open_frames + 1 if is_open else 0
        busy = (bool({"drag", "window_drag"} & self.active_modes.keys())
                or any(self.pinches[c].closed for c in CLICK_CHANNELS))
        if (busy and not self._wave_hold) or self._down or not self.control_enabled:
            self._wave_hold = False
            return is_open and not busy and self.control_enabled and not self._down
        if is_open:
            if not self._wave_hold and self._open_frames >= 2:
                self._wave_hold = True
                self.pointer.rewind(t, WAVE_REWIND_S)
            self._wave_shut_s, self._wave_loose_s, self._wave_point = 0.0, 0.0, 0
        elif self._wave_hold:
            step = min(dt, 0.1)
            _, index, middle, ring, pinky = feat.curls
            apart = feat.pinch[:2].min() > self.pinches["pinch"].off_above
            loose = index < 0.40 and min(middle, (ring + pinky) / 2) - index > 0.15
            self._wave_shut_s += step
            self._wave_loose_s = self._wave_loose_s + step if loose else 0.0
            clear = P.index_pointing(feat) or P.two_fingers_up(feat)
            self._wave_point = self._wave_point + 1 if clear else 0
            if (self._wave_point >= WAVE_POINT_FRAMES or self._wave_loose_s >= WAVE_RELEASE_S
                    or (self._wave_shut_s >= WAVE_GIVE_UP_S and apart)):
                self._wave_hold = False
        return is_open or self._wave_hold

    def _update_scroll_lock(self, feat: HandFeatures) -> None:
        """Let clicks and movement back in once the finger clearly points again."""
        near = feat.pinch[0] < self.pinches["pinch"].off_above
        self._left_near = self._left_near + 1 if near else 0
        if not self._scroll_lock:
            return
        tip, base = feat.raw[8], feat.raw[5]
        pointing = (not self._down and feat.curls[1] < 0.35 and feat.curls[2] > 0.35
                    and feat.pinch[0] > 0.5 and tip[1] < base[1])
        open_hand = self._open_hand(feat) and not self._down and P.two_finger_rise(feat) > 0.5
        self._rearm = self._rearm + 1 if pointing or open_hand else 0
        if self._rearm >= SCROLL_REARM_FRAMES:
            self._scroll_lock = False

    def _middle_nearer(self, feat: HandFeatures) -> bool:
        """The thumb is meeting the middle finger and the index is just close by."""
        return bool(feat.pinch[1] < self.pinches["pinch2"].on_below
                    and feat.pinch[1] < feat.pinch[0] - 0.05
                    and not self.pinches["pinch"].closed)

    def _favour_right_click(self, feat: HandFeatures, t: float) -> list[GestureEvent]:
        """Undo a left pinch that the index only brushed on the way."""
        left = self.pinches["pinch"]
        if (left.closed and not left.holding and t - left.closed_at < 0.15
                and feat.pinch[1] < self.pinches["pinch2"].on_below
                and feat.pinch[1] < feat.pinch[0] - 0.05):
            return left.cancel(t)
        return []

    def _right_click_eligible(self, feat: HandFeatures, t: float) -> bool:
        # Two frames each way: tracking of a folded finger is jumpy, and one
        # stray frame must not turn a resting thumb into a fresh tap.
        self._thumb_far = self._thumb_far + 1 if feat.pinch[1] > RIGHT_TAP_OPEN else 0
        if self._thumb_far >= 2:
            self._thumb_away_at = t
        near = feat.pinch[1] < self.pinches["pinch2"].on_below
        self._right_near = self._right_near + 1 if near else 0
        if P.index_pointing(feat):
            return bool(self._right_near >= 2 and feat.curls[2] < 0.90
                        and t - self._thumb_away_at < RIGHT_TAP_FRESH_S)
        return P.pinch_eligible(feat, 2)

    def _two_fingers(self, feat: HandFeatures, t: float, busy: bool) -> tuple[bool, bool]:
        """(cursor held, scrolling) for index and middle raised together.

        The cursor stops the moment the middle finger comes up, so whatever is
        under it keeps the scroll. Fingers held together then scroll; a V sign
        only holds the cursor.
        """
        if self._down or P.two_fingers_up(feat):
            self._two_ok_at = t
        elif self._two_up and P.two_fingers_still_up(feat):
            self._two_ok_at = t
        shown = t - self._two_ok_at <= (SCROLL_GRACE_S if self._two_up else 0.0)
        up = (not busy and shown
              and any(b.enabled and b.mode == "scroll" for b in self.bindings.bindings)
              and not any(self.pinches[c].closed for c in CLICK_CHANNELS))
        if up and not self._two_up and self.control_enabled and self.pointer.tracking:
            # Raising the finger nudged the aim; go back to before it.
            self.pointer.rewind(t, 0.15)
        self._two_up = up
        spread = P.finger_spread(feat)
        if not up:
            self._joined_since = None
        elif self._down:
            # Tips jitter too much here to tell joined from apart.
            self._joined_since = t if self._joined_since is None else self._joined_since
            self._parted_since = None
        elif self._joined_since is None and spread > SCROLL_JOIN:
            pass
        elif self._joined_since is not None and spread > SCROLL_PART:
            # Spreading must last; the tips jitter when they point down.
            self._parted_since = t if self._parted_since is None else self._parted_since
            if t - self._parted_since >= 0.12:
                self._joined_since = None
        elif self._joined_since is None:
            self._joined_since = t
            self._parted_since = None
        else:
            self._parted_since = None
        return up, self._joined_since is not None and t - self._joined_since >= (
            SCROLL_DELAY_S / 2 if self._scroll_lock else SCROLL_DELAY_S)

    @staticmethod
    def _open_hand(feat: HandFeatures) -> bool:
        return bool(feat.curls[1:].max() < OPEN_HAND_CURL)

    def _pinch_closing(self, feat: HandFeatures, dt: float) -> bool:
        """True while thumb and index are visibly moving together.

        Pointing with the fingertip means the cursor would follow the finger
        as it bends toward the thumb. Holding still while the gap is closing
        fast keeps the click on what the user aimed at.
        """
        gap = float(feat.pinch[0])
        if self._gap_prev is None:
            self._gap_speed = 0.0
        else:
            inst = (gap - self._gap_prev) / max(dt, 1e-3)
            self._gap_speed = 0.5 * self._gap_speed + 0.5 * inst
        if self.settings.pointer.anchor not in ("index", "finger") or self.pinches["pinch"].closed:
            return False
        g = self.settings.gestures
        return gap < g.pinch_off + 0.14 and self._gap_speed < -0.9

    def _window_gesture(self, feat: HandFeatures, palm: np.ndarray, scale: float, t: float) -> bool:
        """Reserve the two simultaneous pinches for a title-bar drag."""
        lookup = self.window_title_bar
        if not self.settings.control_enabled or lookup is None:
            return False
        g = self.settings.gestures
        index, middle = feat.pinch[:2]
        def released(gap: float, finger: int) -> bool:
            # A curled finger resting near the thumb counts as released, or a
            # dropped grip could wait forever and swallow every later pinch.
            return gap > g.pinch_off or not P.pinch_eligible(feat, finger)

        if self._window_wait_open:
            self._window_wait_open = not (released(index, 1) and released(middle, 2))
            return True

        grip = self._window_grip
        if grip is None:
            if ("drag" in self.active_modes or max(index, middle) >= g.pinch_on
                    or not (P.pinch_eligible(feat, 1) and P.pinch_eligible(feat, 2))):
                return False
            # One pinch already held on its own is a click in progress.
            if any(self.pinches[c].closed and t - self.pinches[c].closed_at > WINDOW_GRIP_WINDOW_S
                   for c in CLICK_CHANNELS):
                return False
            for detector in self.pinches.values():
                detector.reset()
            self._window_grip = WindowGrip(palm, self.cursor.position)
            return True

        if max(index, middle) > g.pinch_off:
            self._drop_window()
            self._window_wait_open = not (released(index, 1) and released(middle, 2))
        elif "window_drag" not in self.active_modes:
            moved = float(np.linalg.norm(palm - grip.origin)) / scale
            if grip.lookup is None and moved >= g.drag_move_hand:
                grip.lookup = lookup(grip.point)
                grip.requested_at = t
            if grip.lookup is not None:
                if t - grip.requested_at > 0.18:
                    self._drop_window()
                    self._announce("Title bar unavailable")
                elif grip.lookup.done():
                    if grip.lookup.result():
                        self._enter_mode("window_drag", "window.grab")
                    else:
                        self._drop_window()
                        self._announce("Aim at a title bar")
        return True

    def _drop_window(self) -> None:
        if self._window_grip is None:
            return
        if self._window_grip.lookup is not None:
            self._window_grip.lookup.cancel()
        self._window_grip = None
        self._window_wait_open = True
        self._exit_mode("window_drag")

    # ---- event dispatch --------------------------------------------------
    def _dispatch(self, events: list[GestureEvent], t: float) -> None:
        for ev in events:
            bindings = self.bindings.for_key(ev.name)
            if not bindings:
                continue
            for b in bindings:
                mode = b.mode
                if self.local and not mode and not (
                        ev.name.startswith("pinch") and all(a.type.startswith("mouse.") for a in b.actions)):
                    continue            # nothing that reaches past the window
                if mode:
                    if ev.kind == "enter":
                        self._enter_mode(mode, b.ident)
                    elif ev.kind == "exit":
                        self._exit_mode(mode)
                elif ev.kind in ("fire", "enter"):
                    self._fire(b.actions, b.label or b.trigger.key, ev)

    def _fire(self, actions: list[Action], label: str, ev: GestureEvent) -> None:
        if not self.control_enabled:
            self._note(f"(paused) {label}")
            return
        count = int(ev.detail.get("count", 1))
        resolved = list(actions)
        if count >= 2:
            resolved = [
                Action("mouse.double_click", {"continue_click": True}) if a.type == "mouse.click" else a
                for a in resolved
            ]
        self.runner.last_error = None
        self.runner.run_all(resolved)
        if any(a.type in ("mouse.click", "mouse.double_click", "mouse.right_click") for a in resolved):
            self.pointer.snap.learn()
        if self.runner.last_error:
            self._announce("Action failed")
        else:
            clicks = [a.label for a in resolved if a.type in
                      ("mouse.click", "mouse.double_click", "mouse.right_click", "mouse.middle_click")]
            if ev.name.startswith("sign:"):
                self._announce(label)
            if clicks:
                self._announce(" / ".join(clicks))
        self._note(label if count < 2 else f"{label} (x2)")

    def _announce(self, text: str):
        self._feedback = text
        self._feedback_until = (self._last_t or 0.0) + 1.2

    def _note(self, text: str) -> None:
        self.recent_actions.append(text)
        if len(self.recent_actions) > 100:
            del self.recent_actions[:50]

    def _enter_mode(self, mode: str, ident: str) -> None:
        if mode in self.active_modes:
            return
        if not self.control_enabled:
            return
        self.active_modes[mode] = ident
        if mode in ("drag", "window_drag"):
            self.cursor.drag_start(LEFT)
            self._note("Window move started" if mode == "window_drag" else "Drag started")

    def _exit_mode(self, mode: str) -> None:
        if mode not in self.active_modes:
            return
        del self.active_modes[mode]
        if mode == "window_drag" or (mode == "drag" and self.control_enabled):
            self.cursor.drag_end(LEFT)
            self._note("Drag ended")
            self._announce("Button released")

    def _exit_all_modes(self, t: float) -> None:
        for mode in list(self.active_modes):
            self._exit_mode(mode)
