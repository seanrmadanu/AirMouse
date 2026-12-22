"""Keyboard output: shortcuts, literal text, and media keys."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import Quartz
from pynput.keyboard import Controller, Key

#: Friendly names accepted in shortcut strings, mapped to pynput keys.
ALIASES: dict[str, Key] = {
    "cmd": Key.cmd, "command": Key.cmd, "super": Key.cmd, "win": Key.cmd, "meta": Key.cmd,
    "ctrl": Key.ctrl, "control": Key.ctrl,
    "alt": Key.alt, "option": Key.alt, "opt": Key.alt,
    "shift": Key.shift,
    "enter": Key.enter, "return": Key.enter,
    "esc": Key.esc, "escape": Key.esc,
    "space": Key.space, "spacebar": Key.space,
    "tab": Key.tab, "backspace": Key.backspace, "delete": Key.delete, "del": Key.delete,
    "up": Key.up, "down": Key.down, "left": Key.left, "right": Key.right,
    "home": Key.home, "end": Key.end,
    "pageup": Key.page_up, "pagedown": Key.page_down,
    "capslock": Key.caps_lock,
    "playpause": Key.media_play_pause, "play": Key.media_play_pause,
    "next": Key.media_next, "prev": Key.media_previous, "previous": Key.media_previous,
    "volumeup": Key.media_volume_up, "volumedown": Key.media_volume_down,
    "mute": Key.media_volume_mute, "eject": Key.media_eject,
}
for _i in range(1, 21):
    ALIASES[f"f{_i}"] = getattr(Key, f"f{_i}")

MODIFIERS = {"cmd", "command", "super", "win", "meta", "ctrl", "control",
             "alt", "option", "opt", "shift"}


#: Arrow keys on a Mac keyboard carry the Fn and keypad flags. macOS ignores
#: system shortcuts such as Ctrl-arrow (switch desktop) when they are missing,
#: and pynput does not send them.
ARROWS = {Key.left: 123, Key.right: 124, Key.down: 125, Key.up: 126}
#: Show Desktop is F11 with Fn, sent the same way for the same reason.
F11 = 103
FN_KEYS = {"n": 45}               # Fn-N: Notification Center
_ARROW_FLAGS = Quartz.kCGEventFlagMaskSecondaryFn | Quartz.kCGEventFlagMaskNumericPad
_MOD_FLAGS = {
    Key.cmd: Quartz.kCGEventFlagMaskCommand, Key.ctrl: Quartz.kCGEventFlagMaskControl,
    Key.alt: Quartz.kCGEventFlagMaskAlternate, Key.shift: Quartz.kCGEventFlagMaskShift,
}


def arrow_flags(mods: list) -> int:
    flags = _ARROW_FLAGS
    for m in mods:
        flags |= _MOD_FLAGS[m]
    return flags


class ShortcutError(ValueError):
    pass


def parse_shortcut(spec: str) -> tuple[list, object]:
    """'cmd+shift+4' -> ([Key.cmd, Key.shift], '4'). Raises on nonsense."""
    raw = str(spec).split("+")
    if not raw or any(not seg.strip() for seg in raw):
        raise ShortcutError(f"malformed shortcut {spec!r} (empty segment)")
    parts = [seg.strip().lower() for seg in raw]
    *mods, last = parts
    for m in mods:
        if m not in MODIFIERS:
            raise ShortcutError(f"'{m}' is not a modifier (use cmd/ctrl/alt/shift)")
    keys = [ALIASES[m] for m in mods]
    if last in ALIASES:
        return keys, ALIASES[last]
    if len(last) == 1:
        return keys, last
    raise ShortcutError(f"unknown key '{last}'")


@dataclass
class RecordedKey:
    kind: str
    detail: str = ""
    t: float = field(default_factory=time.perf_counter)


class Keyboard:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.events: list[RecordedKey] = []
        self._kb = None if dry_run else Controller()

    def _record(self, kind: str, detail: str) -> None:
        self.events.append(RecordedKey(kind, detail))
        if len(self.events) > 2000:
            del self.events[:1000]

    def shortcut(self, spec: str) -> None:
        mods, key = parse_shortcut(spec)
        self._record("shortcut", spec)
        if self.dry_run:
            return
        if key in ARROWS:
            for down in (True, False):
                event = Quartz.CGEventCreateKeyboardEvent(None, ARROWS[key], down)
                Quartz.CGEventSetFlags(event, arrow_flags(mods))
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
            return
        if key == Key.f11 and not mods:
            self._fn(F11)
            return
        for m in mods:
            self._kb.press(m)
        try:
            self._kb.press(key)
            self._kb.release(key)
        finally:
            for m in reversed(mods):
                self._kb.release(m)

    def fn_key(self, name: str) -> None:
        """A key pressed together with Fn (Globe)."""
        self._record("shortcut", f"fn+{name}")
        if not self.dry_run:
            self._fn(FN_KEYS[name])

    @staticmethod
    def _fn(code: int) -> None:
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(None, code, down)
            Quartz.CGEventSetFlags(event, Quartz.kCGEventFlagMaskSecondaryFn)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    def type_text(self, text: str) -> None:
        self._record("type", text)
        if not self.dry_run:
            self._kb.type(text)

    def tap(self, name: str) -> None:
        key = ALIASES.get(name.lower(), name)
        self._record("tap", name)
        if not self.dry_run:
            self._kb.press(key)
            self._kb.release(key)
