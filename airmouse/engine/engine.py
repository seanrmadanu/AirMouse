"""The control loop: hand features in, cursor and keyboard actions out."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Settings
from ..control.cursor import LEFT, Cursor
from ..control.keyboard import Keyboard
from ..control.screen import ScreenMapper
from ..vision import poses as P
from ..vision.features import HandFeatures
from ..vision.library import PoseLibrary
from .actions import Action, ActionRunner
from .bindings import BindingStore
from .gestures import GestureEvent, PinchDetector, PoseStabilizer
from .pointer import PointerController
from .sequences import SequenceMatcher, SequenceRecorder

#: Which fingertip each pinch channel watches.
PINCH_CHANNELS = {"pinch": 1, "pinch2": 2, "pinch3": 3}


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
    recent: tuple[str, ...] = ()
    sequence_progress: tuple[str, ...] = ()
    events: tuple[str, ...] = ()
    landmarks: np.ndarray | None = None
    features: HandFeatures | None = None
    note: str = ""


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
        #: Where the pointer sat when each pinch closed, to measure drag intent.
        self._pinch_origin = {name: np.zeros(2) for name in PINCH_CHANNELS}
        self.sequences = SequenceMatcher(g.sequence_step_ms / 1000.0, g.sequence_window_ms / 1000.0)
        self.recorder: SequenceRecorder | None = None

        self.active_modes: dict[str, str] = {}      # mode -> binding id
        self.recent_actions: list[str] = []
        self._last_t: float | None = None
        self.status = EngineStatus()

    # ---- control gate ----------------------------------------------------
    @property
    def control_enabled(self) -> bool:
        return self.settings.control_enabled

    def set_control(self, on: bool) -> None:
        if on == self.settings.control_enabled:
            return
        self.settings.control_enabled = on
        if not on:
            self._release_everything()

    def toggle_control(self) -> None:
        self.set_control(not self.settings.control_enabled)

    def _release_everything(self) -> None:
        """Never leave a mouse button stuck down or a mode latched."""
        if "drag" in self.active_modes:
            self.cursor.drag_end(LEFT)
        self.cursor.release_all()
        self.active_modes.clear()
        self.pointer.reset()

    def reload_settings(self) -> None:
        g = self.settings.gestures
        self.stabilizer.hold_s = g.pose_hold_ms / 1000.0
        for pd in self.pinches.values():
            pd.on_below, pd.off_above = g.pinch_on, g.pinch_off
            pd.tap_max_s = g.click_max_ms / 1000.0
            pd.double_gap_s = g.double_click_ms / 1000.0
            pd.drag_move = g.drag_move_hand
        self.sequences.step_s = g.sequence_step_ms / 1000.0
        self.sequences.window_s = g.sequence_window_ms / 1000.0
        self.mapper.region = list(self.settings.pointer.region)
        self.mapper.refresh()
        p = self.settings.pointer
        self.pointer.filter.mincutoff = p.smoothing_mincutoff
        self.pointer.filter.beta = p.smoothing_beta
        self.pointer.deadzone.radius = p.deadzone_px
        self.pointer.deadzone.min_radius = p.deadzone_min_px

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
    def process(self, feat: HandFeatures | None, t: float) -> EngineStatus:
        dt = 1.0 / 30.0 if self._last_t is None else max(t - self._last_t, 1e-4)
        self._last_t = t
        events: list[GestureEvent] = []

        if feat is None:
            events += self.stabilizer.update("none", t)
            for name, pd in self.pinches.items():
                events += pd.update(1.0, t, eligible=False)
            self._dispatch(events, t)
            self.pointer.update(None, t, dt)
            if self.active_modes:
                self._exit_all_modes(t)
            self.status = EngineStatus(
                tracking=False, control_enabled=self.control_enabled,
                recent=tuple(self.recent_actions[-6:]),
                sequence_progress=tuple(self.sequences.recent[-4:]),
            )
            return self.status

        match = self.classify(feat)
        events += self.stabilizer.update(match.name, t)

        # Measured in the camera's own units and divided by palm length, so the
        # threshold means the same thing near or far from the lens - and is not
        # swamped by the ~2600x amplification of the screen mapping.
        anchor = np.array([float(feat.palm_center[0]), float(feat.palm_center[1])])
        hand = max(float(feat.scale), 1e-6)
        for name, finger in PINCH_CHANNELS.items():
            # A closed fist also brings the thumb near the fingertips, so only
            # treat it as a pinch when that finger is reasonably straight.
            eligible = bool(feat.curls[finger] < 0.55)
            det = self.pinches[name]
            if not det.closed:
                self._pinch_origin[name] = anchor
            moved = float(np.linalg.norm(anchor - self._pinch_origin[name])) / hand
            events += det.update(float(feat.pinch[finger - 1]), t, eligible, moved)

        for ev in events:
            if ev.kind == "enter" and ev.name.startswith("pose:"):
                self.sequences.on_pose_enter(ev.name.split(":", 1)[1], t)
        for ident in self.sequences.update(self.bindings.sequence_specs(), t):
            events.append(GestureEvent(f"seq:{ident}", "fire", t))

        if self.recorder is not None:
            self.recorder.update(self.stabilizer.stable, t)

        self._dispatch(events, t)

        modes = set(self.active_modes)
        if self.control_enabled:
            self.pointer.update(
                feat, t, dt,
                freeze="freeze" in modes,
                scroll="scroll" in modes,
                precision="precision" in modes,
            )
        else:
            self.pointer.on_hand_lost()

        self.status = EngineStatus(
            tracking=True, pose=match.name, pose_label=match.label,
            confidence=match.confidence, source=match.source,
            handedness=feat.handedness, modes=tuple(sorted(modes)),
            control_enabled=self.control_enabled,
            pinch_distance=float(feat.pinch[0]),
            recent=tuple(self.recent_actions[-6:]),
            sequence_progress=tuple(self.sequences.recent[-4:]),
            events=tuple(f"{e.name}/{e.kind}" for e in events),
            landmarks=feat.raw, features=feat,
        )
        return self.status

    # ---- event dispatch --------------------------------------------------
    def _dispatch(self, events: list[GestureEvent], t: float) -> None:
        for ev in events:
            bindings = self.bindings.for_key(ev.name)
            if not bindings:
                continue
            for b in bindings:
                mode = b.mode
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
                Action("mouse.double_click") if a.type == "mouse.click" else a
                for a in resolved
            ]
        self.runner.run_all(resolved)
        self._note(label if count < 2 else f"{label} (x2)")

    def _note(self, text: str) -> None:
        self.recent_actions.append(text)
        if len(self.recent_actions) > 100:
            del self.recent_actions[:50]

    def _enter_mode(self, mode: str, ident: str) -> None:
        if mode in self.active_modes:
            return
        self.active_modes[mode] = ident
        if not self.control_enabled:
            return
        if mode == "drag":
            self.cursor.drag_start(LEFT)
            self._note("Drag started")

    def _exit_mode(self, mode: str) -> None:
        if mode not in self.active_modes:
            return
        del self.active_modes[mode]
        if mode == "drag" and self.control_enabled:
            self.cursor.drag_end(LEFT)
            self._note("Drag ended")

    def _exit_all_modes(self, t: float) -> None:
        for mode in list(self.active_modes):
            self._exit_mode(mode)
