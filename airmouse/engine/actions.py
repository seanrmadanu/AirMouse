"""What a gesture can actually do, and how to run it."""
from __future__ import annotations

import shlex
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable

from ..control.cursor import LEFT, MIDDLE, RIGHT, Cursor
from ..control.keyboard import Keyboard, ShortcutError, parse_shortcut
from ..control.trackpad import Trackpad


@dataclass
class ParamSpec:
    name: str
    kind: str                # "text" | "shortcut" | "int" | "float" | "choice"
    default: object = ""
    label: str = ""
    choices: tuple = ()


@dataclass
class ActionSpec:
    type: str
    label: str
    category: str
    params: tuple[ParamSpec, ...] = ()
    continuous: bool = False     # driven while a pose is held, not fired once
    description: str = ""


#: Everything a gesture can be bound to. The UI builds its editors from this.
REGISTRY: dict[str, ActionSpec] = {}


def _reg(spec: ActionSpec) -> ActionSpec:
    REGISTRY[spec.type] = spec
    return spec


_reg(ActionSpec("mouse.click", "Left click", "Mouse"))
_reg(ActionSpec("mouse.right_click", "Right click", "Mouse"))
_reg(ActionSpec("mouse.middle_click", "Middle click", "Mouse"))
_reg(ActionSpec("mouse.double_click", "Double click", "Mouse"))
_reg(ActionSpec("mouse.drag", "Click and drag", "Mouse", continuous=True,
                description="Holds the left button down for as long as the gesture is held."))
_reg(ActionSpec("mouse.scroll", "Scroll with hand", "Mouse", continuous=True,
                description="Move your hand up/down to scroll while the gesture is held."))
_reg(ActionSpec("mouse.scroll_step", "Scroll a step", "Mouse",
                (ParamSpec("dy", "int", -120, "Vertical amount"),
                 ParamSpec("dx", "int", 0, "Horizontal amount"))))
_reg(ActionSpec("pointer.freeze", "Freeze cursor", "Pointer", continuous=True,
                description="Stops the cursor so you can reposition your hand."))
_reg(ActionSpec("pointer.precision", "Precision mode", "Pointer", continuous=True,
                description="Slows the cursor for fine targeting while held."))
_reg(ActionSpec("pointer.recenter", "Recentre cursor", "Pointer"))
_reg(ActionSpec("key.shortcut", "Keyboard shortcut", "Keyboard",
                (ParamSpec("keys", "shortcut", "cmd+c", "Keys"),)))
_reg(ActionSpec("key.type", "Type text", "Keyboard",
                (ParamSpec("text", "text", "", "Text"),)))
_reg(ActionSpec("key.tap", "Press a key", "Keyboard",
                (ParamSpec("key", "text", "enter", "Key"),)))
_reg(ActionSpec("app.launch", "Open an app", "System",
                (ParamSpec("app", "text", "Safari", "Application"),)))
_reg(ActionSpec("url.open", "Open a URL", "System",
                (ParamSpec("url", "text", "https://", "URL"),)))
_reg(ActionSpec("shell.run", "Run a command", "System",
                (ParamSpec("command", "text", "", "Shell command"),)))
_reg(ActionSpec("trackpad.zoom", "Zoom in and out", "Trackpad", continuous=True,
                description="Follows the distance between your two pinching hands."))
_reg(ActionSpec("trackpad.rotate", "Rotate", "Trackpad", continuous=True,
                description="Follows the twist of your hand."))
_reg(ActionSpec("trackpad.smart_zoom", "Smart zoom", "Trackpad"))
_reg(ActionSpec("system.mission_control", "Mission Control", "System"))
_reg(ActionSpec("system.app_expose", "App Exposé", "System"))
_reg(ActionSpec("system.show_desktop", "Show desktop", "System"))
_reg(ActionSpec("system.apps", "Open Apps (was Launchpad)", "System"))
_reg(ActionSpec("system.notifications", "Notification Center", "System"))
_reg(ActionSpec("system.look_up", "Look up", "System"))
_reg(ActionSpec("system.back", "Back a page", "System"))
_reg(ActionSpec("system.forward", "Forward a page", "System"))
#: Actions macOS already has a keyboard shortcut for.
SYSTEM_KEYS = {
    "system.mission_control": "ctrl+up", "system.app_expose": "ctrl+down",
    "system.show_desktop": "f11", "system.look_up": "cmd+ctrl+d",
    "system.back": "cmd+[", "system.forward": "cmd+]",
}
_reg(ActionSpec("airmouse.toggle_control", "Pause / resume AirMouse", "AirMouse"))
_reg(ActionSpec("airmouse.wait", "Wait", "AirMouse",
                (ParamSpec("ms", "int", 200, "Milliseconds"),)))

CONTINUOUS_TYPES = frozenset(t for t, s in REGISTRY.items() if s.continuous)


@dataclass
class Action:
    type: str
    params: dict = field(default_factory=dict)

    @property
    def spec(self) -> ActionSpec | None:
        return REGISTRY.get(self.type)

    @property
    def label(self) -> str:
        spec = self.spec
        if spec is None:
            return self.type
        detail = ""
        if self.type == "key.shortcut":
            detail = f" ({self.params.get('keys', '')})"
        elif self.type == "key.type":
            text = str(self.params.get("text", ""))
            detail = f" ({text[:18]}{'...' if len(text) > 18 else ''})"
        elif self.type in ("app.launch", "url.open", "shell.run"):
            key = {"app.launch": "app", "url.open": "url", "shell.run": "command"}[self.type]
            detail = f" ({str(self.params.get(key, ''))[:22]})"
        return spec.label + detail

    @property
    def is_continuous(self) -> bool:
        return self.type in CONTINUOUS_TYPES

    def to_dict(self) -> dict:
        return {"type": self.type, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, d: dict) -> "Action":
        return cls(type=d["type"], params=dict(d.get("params", {})))


def validate(action: Action) -> str | None:
    """Human-readable problem with this action, or None when it is fine."""
    spec = action.spec
    if spec is None:
        return f"Unknown action '{action.type}'"
    if action.type == "key.shortcut":
        try:
            parse_shortcut(str(action.params.get("keys", "")))
        except ShortcutError as e:
            return str(e)
    if action.type == "shell.run" and not str(action.params.get("command", "")).strip():
        return "Command is empty"
    if action.type == "app.launch" and not str(action.params.get("app", "")).strip():
        return "No application chosen"
    if action.type == "url.open":
        url = str(action.params.get("url", "")).strip()
        schemes = ("http://", "https://", "file://", "mailto:")
        if not url.startswith(schemes):
            return "URL must start with http://, https://, file:// or mailto:"
        rest = next(url[len(s):] for s in schemes if url.startswith(s))
        if not rest.strip():
            return "URL is only a scheme - add the address after it."
    return None


class ActionRunner:
    """Executes actions. Continuous actions are handled by the engine, not here."""

    def __init__(self, cursor: Cursor, keyboard: Keyboard, hooks: dict[str, Callable] | None = None,
                 dry_run: bool = False):
        self.cursor = cursor
        self.keyboard = keyboard
        self.hooks = hooks or {}
        self.dry_run = dry_run
        self.trackpad = Trackpad(dry_run)
        self.log: list[str] = []
        self.last_error: str | None = None

    def _note(self, msg: str) -> None:
        self.log.append(msg)
        if len(self.log) > 500:
            del self.log[:250]

    def run_all(self, actions: list[Action]) -> None:
        for action in actions:
            try:
                self.run(action)
            except Exception as exc:                      # keep one bad binding from killing the loop
                self.last_error = f"{action.type}: {exc}"
                self._note(f"ERROR {self.last_error}")

    def run(self, action: Action) -> None:
        t = action.type
        p = action.params
        if action.is_continuous:
            return                                        # engine drives these while held
        self._note(action.label)

        if t == "mouse.click":
            self.cursor.click(LEFT)
        elif t == "mouse.right_click":
            self.cursor.click(RIGHT)
        elif t == "mouse.middle_click":
            self.cursor.click(MIDDLE)
        elif t == "mouse.double_click":
            if p.get("continue_click"):
                self.cursor.click(LEFT, count=2, first_count=2)
            else:
                self.cursor.double_click()
        elif t == "mouse.scroll_step":
            self.cursor.scroll(dx=float(p.get("dx", 0)), dy=float(p.get("dy", -120)))
        elif t == "pointer.recenter":
            hook = self.hooks.get("recenter")
            if hook:
                hook()
        elif t == "key.shortcut":
            self.keyboard.shortcut(str(p.get("keys", "")))
        elif t == "key.type":
            self.keyboard.type_text(str(p.get("text", "")))
        elif t == "key.tap":
            self.keyboard.tap(str(p.get("key", "enter")))
        elif t in SYSTEM_KEYS:
            self.keyboard.shortcut(SYSTEM_KEYS[t])
        elif t == "trackpad.smart_zoom":
            self.trackpad.smart_zoom()
        elif t == "system.apps":
            self._spawn(["open", "-a", "Apps"])
        elif t == "system.notifications":
            self.keyboard.fn_key("n")
        elif t == "app.launch":
            self._spawn(["open", "-a", str(p.get("app", ""))])
        elif t == "url.open":
            self._spawn(["open", str(p.get("url", ""))])
        elif t == "shell.run":
            cmd = str(p.get("command", ""))
            if cmd.strip():
                self._spawn(shlex.split(cmd))
        elif t == "airmouse.toggle_control":
            hook = self.hooks.get("toggle_control")
            if hook:
                hook()
        elif t == "airmouse.wait":
            time.sleep(max(0, int(p.get("ms", 200))) / 1000.0)
        else:
            raise ValueError(f"unhandled action type {t}")

    def _spawn(self, argv: list[str]) -> None:
        if self.dry_run:
            self._note("spawn " + " ".join(argv))
            return
        subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
