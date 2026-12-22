"""Which gesture does what: storage, defaults and validation."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .. import config
from .actions import Action, validate as validate_action
from .sequences import SequenceSpec, conflicts_with, prefix_conflicts

#: Action types that run for as long as the gesture is held, and the mode each drives.
MODE_FOR_ACTION = {
    "pointer.freeze": "freeze",
    "pointer.precision": "precision",
    "mouse.scroll": "scroll",
    "mouse.drag": "drag",
}


@dataclass
class Trigger:
    key: str                          # "pose:peace" | "pinch:tap" | "seq:<id>"
    poses: tuple[str, ...] = ()       # only meaningful for sequences

    @property
    def kind(self) -> str:
        return self.key.split(":", 1)[0]

    @property
    def is_sequence(self) -> bool:
        return self.key.startswith("seq:")

    def to_dict(self) -> dict:
        return {"key": self.key, "poses": list(self.poses)}

    @classmethod
    def from_dict(cls, d: dict) -> "Trigger":
        return cls(key=d["key"], poses=tuple(d.get("poses", ())))


@dataclass
class Binding:
    ident: str
    trigger: Trigger
    actions: list[Action]
    label: str = ""
    enabled: bool = True
    builtin: bool = False

    @property
    def mode(self) -> str | None:
        """The continuous mode this binding drives, if any."""
        for a in self.actions:
            m = MODE_FOR_ACTION.get(a.type)
            if m:
                return m
        return None

    @property
    def summary(self) -> str:
        return ", ".join(a.label for a in self.actions) or "(nothing)"

    def to_dict(self) -> dict:
        return {
            "ident": self.ident, "trigger": self.trigger.to_dict(),
            "actions": [a.to_dict() for a in self.actions],
            "label": self.label, "enabled": self.enabled, "builtin": self.builtin,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Binding":
        return cls(
            ident=d.get("ident") or uuid.uuid4().hex[:8],
            trigger=Trigger.from_dict(d["trigger"]),
            actions=[Action.from_dict(a) for a in d.get("actions", [])],
            label=d.get("label", ""), enabled=d.get("enabled", True),
            builtin=d.get("builtin", False),
        )


def _b(ident: str, key: str, actions: list[Action], label: str) -> Binding:
    return Binding(ident, Trigger(key), actions, label=label, builtin=True)


def default_bindings() -> list[Binding]:
    """The out-of-the-box gesture set: everything a mouse does, nothing surprising."""
    return [
        _b("click", "pinch:tap", [Action("mouse.click")],
           "Pinch thumb and index to click (pinch twice quickly to double-click)"),
        _b("drag", "pinch:hold", [Action("mouse.drag")],
           "Hold the pinch and move to drag"),
        _b("rclick", "pinch2:tap", [Action("mouse.right_click")],
           "Pinch thumb and middle finger to right-click"),
        _b("scroll", "pose:peace", [Action("mouse.scroll")],
           "Two fingers together, pointed up or down, to scroll (spread them to stop)"),
        _b("freeze", "pose:fist", [Action("pointer.freeze")],
           "Make a fist to park the cursor and reposition your hand"),
        _b("precision", "pose:horns", [Action("pointer.precision")],
           "Index and pinky up slows the cursor for fine targeting"),
        # A trackpad swipe moving left brings in what is to the right.
        _b("swipe_left", "swipe:left", [Action("key.shortcut", {"keys": "ctrl+right"})],
           "Swipe your open hand right to left to go to the next desktop or full-screen app"),
        _b("swipe_right", "swipe:right", [Action("key.shortcut", {"keys": "ctrl+left"})],
           "Swipe your open hand left to right to go back"),
        _b("zoom", "zoom:hands", [Action("trackpad.zoom")], "Zoom"),
        _b("mission", "sign:palm_up", [Action("system.mission_control")], "Mission Control"),
        _b("expose", "sign:palm_down", [Action("system.app_expose")], "App Exposé"),
        _b("apps", "sign:gather", [Action("system.apps")], "Apps"),
        _b("desktop", "sign:burst", [Action("system.show_desktop")], "Show desktop"),
        _b("back", "sign:thumb_left", [Action("system.back")], "Back"),
        _b("forward", "sign:thumb_right", [Action("system.forward")], "Forward"),
        _b("lookup", "sign:thumb_up", [Action("system.look_up")], "Look up"),
        _b("smartzoom", "sign:thumb_down", [Action("trackpad.smart_zoom")], "Smart zoom"),
        _b("notifications", "sign:pinky", [Action("system.notifications")], "Notification Center"),
        _b("rotate", "sign:shaka", [Action("trackpad.rotate")], "Rotate"),
    ]


class BindingStore:
    def __init__(self, bindings: list[Binding] | None = None, path: Path | None = None):
        self.path = path or config.BINDINGS_PATH
        self.bindings: list[Binding] = list(bindings) if bindings is not None else default_bindings()
        self.removed_builtins: list[str] = []

    # ---- persistence -----------------------------------------------------
    @classmethod
    def load(cls, path: Path | None = None) -> "BindingStore":
        path = path or config.BINDINGS_PATH
        if not path.exists():
            return cls(path=path)
        try:
            raw = json.loads(path.read_text())
            items = [Binding.from_dict(d) for d in raw.get("bindings", [])]
            if not items:
                return cls(path=path)
            # Built-in gestures added in a later version join existing setups.
            known = {b.ident for b in items} | set(raw.get("removed_builtins", []))
            items += [b for b in default_bindings() if b.ident not in known]
            store = cls(items, path=path)
            store.removed_builtins = list(raw.get("removed_builtins", []))
            return store
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            return cls(path=path)

    def save(self) -> None:
        config.ensure_home()
        payload = {"version": 1, "bindings": [b.to_dict() for b in self.bindings],
                   "removed_builtins": self.removed_builtins}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.path)

    def restore_defaults(self) -> None:
        custom = [b for b in self.bindings if not b.builtin]
        self.bindings = default_bindings() + custom
        self.removed_builtins = []

    # ---- queries ---------------------------------------------------------
    def __iter__(self):
        return iter(self.bindings)

    def __len__(self) -> int:
        return len(self.bindings)

    def get(self, ident: str) -> Binding | None:
        return next((b for b in self.bindings if b.ident == ident), None)

    def for_key(self, key: str) -> list[Binding]:
        return [b for b in self.bindings if b.enabled and b.trigger.key == key]

    def sequence_specs(self) -> list[SequenceSpec]:
        out = []
        for b in self.bindings:
            if b.enabled and b.trigger.is_sequence and len(b.trigger.poses) >= 2:
                out.append(SequenceSpec(b.ident, b.trigger.poses, b.label))
        return out

    def mode_bindings(self) -> dict[str, Binding]:
        """Trigger key -> binding, for the bindings that drive a continuous mode."""
        return {b.trigger.key: b for b in self.bindings if b.enabled and b.mode}

    def poses_in_use(self) -> set[str]:
        used = set()
        for b in self.bindings:
            if b.trigger.key.startswith("pose:"):
                used.add(b.trigger.key.split(":", 1)[1])
            used.update(b.trigger.poses)
        return used

    # ---- editing ---------------------------------------------------------
    def add(self, binding: Binding) -> None:
        self.bindings.append(binding)

    def remove(self, ident: str) -> bool:
        n = len(self.bindings)
        if any(b.ident == ident and b.builtin for b in self.bindings):
            self.removed_builtins.append(ident)
        self.bindings = [b for b in self.bindings if b.ident != ident]
        return len(self.bindings) != n

    def new_sequence_binding(self, poses: tuple[str, ...], actions: list[Action],
                             label: str = "") -> Binding:
        ident = "seq" + uuid.uuid4().hex[:6]
        return Binding(ident, Trigger(f"seq:{ident}", tuple(poses)), actions,
                       label=label or " then ".join(poses))

    # ---- validation ------------------------------------------------------
    def check_new_sequence(self, poses: tuple[str, ...]) -> str | None:
        """Why this chord cannot be added, or None when it is fine."""
        if len(poses) < 2:
            return "A shortcut needs at least two poses."
        if any(poses[i] == poses[i + 1] for i in range(len(poses) - 1)):
            return "The same pose twice in a row cannot be told apart - vary the poses."
        clash = conflicts_with(poses, self.sequence_specs())
        if clash:
            other = self.get(clash)
            name = other.label if other else clash
            return f"This overlaps the existing shortcut '{name}'. One is a prefix of the other."
        return None

    def problems(self) -> list[str]:
        """Everything wrong with the current set, for the UI to surface."""
        out: list[str] = []
        for b in self.bindings:
            if not b.enabled:
                continue
            for a in b.actions:
                err = validate_action(a)
                if err:
                    out.append(f"{b.label or b.trigger.key}: {err}")
        for short, long in prefix_conflicts(self.sequence_specs()):
            a, z = self.get(short), self.get(long)
            out.append(
                f"Shortcut '{a.label if a else short}' is a prefix of "
                f"'{z.label if z else long}' and will fire first."
            )
        modes = self.mode_bindings()
        mode_poses = {k.split(":", 1)[1] for k in modes if k.startswith("pose:")}
        for b in self.bindings:
            if not (b.enabled and b.trigger.is_sequence):
                continue
            overlap = mode_poses.intersection(b.trigger.poses)
            if overlap:
                out.append(
                    f"Shortcut '{b.label or b.ident}' uses {', '.join(sorted(overlap))}, "
                    f"which also switches modes while you perform it."
                )
        seen: dict[str, str] = {}
        for b in self.bindings:
            if b.enabled and not b.trigger.is_sequence:
                if b.trigger.key in seen:
                    out.append(f"{b.trigger.key} is bound twice - both will run.")
                seen[b.trigger.key] = b.ident
        return out
