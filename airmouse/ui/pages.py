"""The four screens of the AirMouse window: Home, Gestures, Settings and Help."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from .. import permissions
from ..config import CameraSettings, GestureSettings, PointerSettings
from ..engine.actions import Action
from ..engine.bindings import Binding, Trigger
from ..vision import poses as P
from ..vision.camera import list_cameras
from . import theme
from .preview import CameraPreview
from .recorder import ActionDialog, PoseRecorderDialog, SequenceRecorderDialog

from ..engine.shapes import SIGNS

PINCH_LABELS = {
    "pinch:tap": "Pinch thumb + index",
    "pinch:hold": "Pinch and hold",
    "pinch2:tap": "Pinch thumb + middle",
    "pinch2:hold": "Pinch middle and hold",
    "pinch3:tap": "Pinch thumb + ring",
}
#: Triggers offered when the user adds a binding by hand.
ASSIGNABLE_TRIGGERS = list(PINCH_LABELS) + [f"pose:{n}" for n in (
    "open_palm", "fist", "point", "peace", "three", "four", "gun", "horns",
    "shaka", "pinky_up", "thumbs_up", "thumbs_down", "ok",
)]


def trigger_label(trigger: Trigger, library=None) -> str:
    key = trigger.key
    if key in PINCH_LABELS:
        return PINCH_LABELS[key]
    if key.startswith("pose:"):
        name = key.split(":", 1)[1]
        if library is not None and name in library:
            return library.poses[name].label + "  (yours)"
        return P.LABELS.get(name, name.replace("_", " ").title())
    if key in SIGNS:
        return SIGNS[key][1]
    if key == "zoom:hands":
        return "Pinch with both hands, move apart or together"
    if key == "swipe:left":
        return "Swipe open hand ←"
    if key == "swipe:right":
        return "Swipe open hand →"
    if key.startswith("seq:"):
        return "  ->  ".join(P.LABELS.get(p, p.replace("_", " ").title())
                             for p in trigger.poses)
    return key


class ScrollFrame(tk.Frame):
    """A vertically scrollable container."""

    def __init__(self, parent, bg: str = theme.BG, **kw):
        super().__init__(parent, bg=bg, **kw)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview,
                            style="Air.Vertical.TScrollbar")
        bar.pack(side="right", fill="y")
        self.canvas.configure(yscrollcommand=bar.set, yscrollincrement=1)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._resize)
        self.canvas.bind("<Configure>", self._stretch)

    def _resize(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _stretch(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)

    @staticmethod
    def under_pointer(widget, x, y):
        widget = widget.winfo_containing(x, y)
        while widget is not None and not isinstance(widget, ScrollFrame):
            widget = widget.master
        return widget

    @staticmethod
    def handle_wheel(event):
        widget = ScrollFrame.under_pointer(event.widget, event.x_root, event.y_root)
        if widget is None or widget.canvas.yview() == (0.0, 1.0):
            return
        if event.num in (4, 5):
            units = -3 if event.num == 4 else 3
        elif widget.tk.call("tk", "windowingsystem") == "win32":
            units = -int(event.delta / 120) * 3
        else:
            units = -event.delta
        widget.canvas.yview_scroll(12 * units, "units")
        return "break"


class Page(tk.Frame):
    def __init__(self, app, **kw):
        super().__init__(app.content, bg=theme.BG, **kw)
        self.app = app

    def on_show(self) -> None:
        pass

    def on_tick(self, snap) -> None:
        pass


# ---------------------------------------------------------------------------

class PinchControls(tk.Frame):
    """Shared pinch sliders for the camera view and Click & drag settings."""

    def __init__(self, parent, app, *, compact: bool = False):
        super().__init__(parent, bg=theme.PANEL)
        self.app = app
        specs = (
            ("pinch_on", "Close below", 0.15, 0.65,
             "Higher values accept a wider pinch."),
            ("pinch_off", "Release above", 0.16, 0.85,
             "A recognized pinch clicks as your fingers open past this point."),
            ("pinch_zero", "Gap zero point", 0.0, 0.55,
             "Set this to the measured touch gap so touching fingers read 0.00 in the preview."),
        )
        self.sliders: dict[str, theme.Slider] = {}
        for column, (field, label, lo, hi, hint) in enumerate(specs):
            slider = theme.Slider(
                self, label, lo, hi, getattr(app.settings.gestures, field),
                lambda value, key=field: self._set(key, value),
                hint="" if compact else hint,
            )
            self.sliders[field] = slider
            if compact:
                slider.scale.configure(length=105)
                slider.grid(row=0, column=column, sticky="ew", padx=7, pady=6)
                self.columnconfigure(column, weight=1, uniform="pinch")
            else:
                slider.pack(fill="x", pady=6)

    def refresh(self) -> None:
        for field, slider in self.sliders.items():
            slider.set_value(getattr(self.app.settings.gestures, field))

    def _set(self, field: str, value: float) -> None:
        gestures = self.app.settings.gestures
        setattr(gestures, field, round(value, 3))
        release = round(max(gestures.pinch_off, gestures.pinch_on + 0.01), 3)
        if gestures.pinch_off != release:
            gestures.pinch_off = release
            self.sliders["pinch_off"].set_value(release)
        self.app.settings_changed()


class HomePage(Page):
    """Live camera, pinch controls, and gesture feedback."""

    def __init__(self, app):
        super().__init__(app)
        left = tk.Frame(self, bg=theme.BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 16))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        camera_head = tk.Frame(left, bg=theme.BG)
        camera_head.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        tk.Label(camera_head, text="Camera", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(16, "bold")).pack(side="left")
        self.fps_label = tk.Label(camera_head, text="", bg=theme.BG, fg=theme.FAINT,
                                  font=theme.font(10, mono=True))
        self.fps_label.pack(side="right")
        self.mini_btn = theme.FlatButton(camera_head, "Open mini window", self.toggle_mini,
                                         size=11, pad=(12, 4))
        self.mini_btn.pack(side="left", padx=(14, 0))
        self.record_btn = theme.FlatButton(camera_head, "Record screen", app.toggle_recording,
                                           size=11, pad=(12, 4))
        self.record_btn.pack(side="left", padx=(6, 0))
        tk.Label(camera_head, text="⌃⌥S", bg=theme.BG, fg=theme.FAINT,
                 font=theme.font(11)).pack(side="left", padx=(6, 0))

        self.preview = CameraPreview(left, 480, 420)
        self.preview.grid(row=1, column=0, sticky="nsew")

        self.pinch_controls = PinchControls(left, app, compact=True)
        self.pinch_controls.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        strip = tk.Frame(left, bg=theme.BG)
        strip.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.track_badge = theme.Badge(strip, "No camera", theme.FAINT)
        self.track_badge.pack(side="left")
        self.pose_badge = theme.Badge(strip, "-", theme.MUTED)
        self.pose_badge.pack(side="left", padx=(6, 0))
        self.live_gap = tk.Label(strip, text="Live gap —", bg=theme.BG, fg=theme.MUTED,
                                 font=theme.font(11, mono=True))
        self.live_gap.pack(side="right")

        hands = tk.Frame(left, bg=theme.BG)
        hands.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        tk.Label(hands, text="Mouse hand", bg=theme.BG, fg=theme.MUTED,
                 font=theme.font(11, "bold")).pack(side="left", padx=(0, 8))
        self.hand_btns = {
            side: theme.FlatButton(hands, side, lambda s=side: self.set_hand(s), size=11, pad=(12, 4))
            for side in ("Left", "Right")
        }
        for btn in self.hand_btns.values():
            btn.pack(side="left", padx=(0, 4))
        self.hand_note = tk.Label(hands, text="", bg=theme.BG, fg=theme.FAINT, font=theme.font(11))
        self.hand_note.pack(side="left", padx=(8, 0))
        self._show_hand()

        right = tk.Frame(self, bg=theme.BG, width=238)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        tk.Label(right, text="Your gestures", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(14, "bold")).pack(anchor="w", pady=(0, 9))
        self.cheat = ScrollFrame(right)
        self.cheat.pack(fill="both", expand=True)
        self._rows: dict[str, tuple] = {}
        self.build_cheatsheet()

    def toggle_mini(self) -> None:
        self.app.show_mini(self.app.mini is None)

    def show_recording(self, text: str, on: bool) -> None:
        self.record_btn.set_text(text)
        self.record_btn.set_kind("primary" if on else "ghost")

    def show_mini_state(self, on: bool) -> None:
        self.mini_btn.set_text("Close mini window" if on else "Open mini window")

    def set_hand(self, side: str) -> None:
        self.app.settings.camera.primary_hand = side
        self.app.settings_changed()
        self._show_hand()

    def _show_hand(self) -> None:
        side = self.app.settings.camera.primary_hand
        for name, btn in self.hand_btns.items():
            btn.set_kind("primary" if name == side else "ghost")
        self.hand_note.configure(text=f"Your {'left' if side == 'Right' else 'right'} hand is ignored")

    def build_cheatsheet(self) -> None:
        for w in self.cheat.inner.winfo_children():
            w.destroy()
        self._rows.clear()
        for b in self.app.bindings:
            if not b.enabled:
                continue
            row = tk.Frame(self.cheat.inner, bg=theme.PANEL, highlightbackground=theme.PANEL,
                           highlightthickness=1)
            row.pack(fill="x", pady=(0, 3))
            name = tk.Label(row, text=trigger_label(b.trigger, self.app.library),
                            bg=theme.PANEL, fg=theme.TEXT, font=theme.font(12, "bold"),
                            anchor="w", wraplength=208, justify="left")
            name.pack(anchor="w", padx=10, pady=(7, 0))
            desc = tk.Label(row, text=b.summary, bg=theme.PANEL, fg=theme.MUTED,
                            font=theme.font(11), anchor="w", wraplength=208, justify="left")
            desc.pack(anchor="w", padx=10, pady=(0, 7))
            self._rows[b.trigger.key] = (row, name, desc)

    def on_show(self) -> None:
        self.build_cheatsheet()
        self.pinch_controls.refresh()
        self.preview.region = list(self.app.runtime.mapper.region)

    def on_tick(self, snap) -> None:
        status = snap.status
        self.preview.region = list(self.app.runtime.mapper.region)
        if snap.frame is None:
            self.preview.set_placeholder(
                self.app.runtime.error or "Camera off.\nIf this persists, check Settings > Permissions."
            )
        else:
            self.preview.update_frame(snap.frame, status)

        if status.tracking:
            self.track_badge.set(f"Tracking {status.handedness or ''}".strip(), theme.GOOD)
            label = status.pose_label or "unrecognised"
            if status.source == "custom":
                label += " (yours)"
            self.pose_badge.set(label, theme.ACCENT if status.pose != "none" else theme.FAINT)
        else:
            other = "Left" if self.app.settings.camera.primary_hand == "Right" else "Right"
            ignored = self.app.runtime.started and self.app.runtime.primary.ignored
            self.track_badge.set(f"{other} hand ignored" if ignored else "No hand", theme.WARN if self.app.runtime.started else theme.FAINT)
            self.pose_badge.set("-", theme.FAINT)

        if status.control_enabled and status.modes:
            self.pose_badge.set(status.control_state, theme.GOOD)

        self.fps_label.configure(text=f"{snap.fps:4.1f} fps   {snap.detect_ms:4.1f} ms")
        gap = f"{status.pinch_distance:.2f}" if status.tracking else "—"
        self.live_gap.configure(text=f"Live gap {gap}")

        active = set(status.modes)
        for b in self.app.bindings:
            entry = self._rows.get(b.trigger.key)
            if not entry:
                continue
            row, name, desc = entry
            lit = (b.mode in active) if b.mode else (b.trigger.key.startswith(f"pose:{status.pose}"))
            bg = theme.PANEL_HI if lit else theme.PANEL
            row.configure(bg=bg, highlightbackground=theme.ACCENT if lit else theme.PANEL)
            name.configure(bg=bg)
            desc.configure(bg=bg)



# ---------------------------------------------------------------------------

#: How the Gestures page groups bindings, in display order.
GESTURE_GROUPS = [
    ("pinch", "Pinches", "Click, drag and right-click."),
    ("pose", "Hand shapes", "Hold a shape to switch mode or fire an action."),
    ("trackpad", "Trackpad gestures", "Hold each sign for half a second. These need Take control."),
    ("custom", "Your hand shapes", "Shapes you recorded. Record one with + New."),
    ("seq", "Pose sequences", "A run of shapes held in order, bound to an action."),
]


class GesturesPage(Page):
    """Every gesture grouped by kind, with one entry point for adding more."""

    def __init__(self, app):
        super().__init__(app)
        head = tk.Frame(self, bg=theme.BG)
        head.pack(fill="x", pady=(0, 12))
        tk.Label(head, text="Gestures", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(18, "bold")).pack(side="left")
        self.new_btn = theme.FlatButton(head, "+ New", self.open_new_menu, kind="primary")
        self.new_btn.pack(side="right")

        self.warnings = tk.Label(self, text="", bg=theme.BG, fg=theme.WARN,
                                 font=theme.font(11), wraplength=820, justify="left")

        self.list = ScrollFrame(self)
        self.list.pack(fill="both", expand=True)

        foot = tk.Frame(self, bg=theme.BG)
        foot.pack(fill="x", pady=(10, 0))
        theme.FlatButton(foot, "Restore default gestures", self.restore,
                         kind="quiet").pack(side="left")

    def on_show(self) -> None:
        self.rebuild()

    def open_new_menu(self) -> None:
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(label="Record a new hand shape…", command=self.record_pose)
        menu.add_command(label="Record a pose sequence…", command=self.record_sequence)
        menu.add_separator()
        menu.add_command(label="Assign an existing gesture…", command=self.add_binding)
        btn = self.new_btn
        try:
            menu.tk_popup(btn.winfo_rootx(), btn.winfo_rooty() + btn.winfo_height())
        finally:
            menu.grab_release()

    # ---- layout ----------------------------------------------------------
    def _custom_pose(self, b: Binding) -> str | None:
        key = b.trigger.key
        if key.startswith("pose:") and key[5:] in self.app.library:
            return key[5:]
        return None

    def _group_of(self, b: Binding) -> str:
        key = b.trigger.key
        if key.startswith("seq:"):
            return "seq"
        if key in SIGNS or key == "zoom:hands":
            return "trackpad"
        if self._custom_pose(b):
            return "custom"
        if key.startswith("pose:"):
            return "pose"
        return "pinch"

    def rebuild(self) -> None:
        for w in self.list.inner.winfo_children():
            w.destroy()
        self._show_problems()

        grouped: dict[str, list[Binding]] = {key: [] for key, _, _ in GESTURE_GROUPS}
        for b in self.app.bindings:
            grouped[self._group_of(b)].append(b)
        bound = {self._custom_pose(b) for b in grouped["custom"]}
        unbound = [n for n in self.app.library.names() if n not in bound]

        for key, title, caption in GESTURE_GROUPS:
            rows = grouped[key]
            extra = unbound if key == "custom" else []
            if not rows and not extra and key in ("pinch", "pose"):
                continue
            self._section(title, caption)
            for b in rows:
                self._row(b)
            for name in extra:
                self._unbound_row(name)
            if not rows and not extra:
                tk.Label(self.list.inner, text="Nothing yet.", bg=theme.BG, fg=theme.FAINT,
                         font=theme.font(11)).pack(anchor="w", padx=4, pady=(0, 4))

    def _show_problems(self) -> None:
        problems = self.app.bindings.problems()
        self.warnings.configure(text="\n".join(problems[:4]))
        if problems:
            self.warnings.pack(anchor="w", pady=(0, 8), before=self.list)
        else:
            self.warnings.pack_forget()

    def _section(self, title: str, caption: str) -> None:
        head = tk.Frame(self.list.inner, bg=theme.BG)
        head.pack(fill="x", pady=(14, 4), padx=2)
        tk.Label(head, text=title, bg=theme.BG, fg=theme.FAINT,
                 font=theme.font(12, "bold")).pack(side="left")
        tk.Label(head, text=caption, bg=theme.BG, fg=theme.FAINT,
                 font=theme.font(10)).pack(side="left", padx=(10, 0))

    def _row_frame(self) -> tuple[tk.Frame, tk.Frame, tk.Frame]:
        row = tk.Frame(self.list.inner, bg=theme.PANEL)
        row.pack(fill="x", pady=(0, 3))
        left = tk.Frame(row, bg=theme.PANEL)
        left.pack(side="left", fill="x", expand=True, padx=12, pady=8)
        right = tk.Frame(row, bg=theme.PANEL)
        right.pack(side="right", padx=10)
        return row, left, right

    def _row(self, b: Binding) -> None:
        _, left, right = self._row_frame()
        pose = self._custom_pose(b)
        if pose:
            recorded = self.app.library.poses[pose]
            title = recorded.label
            detail = f"{b.summary}   ·   {len(recorded.samples)} samples"
        else:
            title = trigger_label(b.trigger, self.app.library)
            detail = b.summary
            if b.trigger.key in SIGNS:
                detail += "   ·   " + SIGNS[b.trigger.key][0]
            elif b.trigger.key == "zoom:hands":
                detail += "   ·   Hands apart zooms in, together zooms out"
        tk.Label(left, text=title, bg=theme.PANEL,
                 fg=theme.TEXT if b.enabled else theme.FAINT,
                 font=theme.font(13, "bold"), anchor="w").pack(anchor="w")
        tk.Label(left, text=detail, bg=theme.PANEL, fg=theme.MUTED,
                 font=theme.font(11), anchor="w").pack(anchor="w")

        if not b.builtin:
            delete = (lambda n=pose: self.delete_pose(n)) if pose else \
                     (lambda i=b.ident: self.delete(i))
            theme.FlatButton(right, "Delete", delete, kind="quiet", size=11,
                             pad=(10, 4)).pack(side="right", padx=(6, 0))
        theme.FlatButton(right, "Change", lambda i=b.ident: self.change(i),
                         kind="ghost", size=11, pad=(10, 4)).pack(side="right", padx=6)
        theme.Toggle(right, b.enabled, lambda v, i=b.ident: self.set_enabled(i, v),
                     bg=theme.PANEL).pack(side="right")

    def _unbound_row(self, name: str) -> None:
        _, left, right = self._row_frame()
        pose = self.app.library.poses[name]
        tk.Label(left, text=pose.label, bg=theme.PANEL, fg=theme.TEXT,
                 font=theme.font(13, "bold"), anchor="w").pack(anchor="w")
        tk.Label(left, text=f"Not assigned yet   ·   {len(pose.samples)} samples",
                 bg=theme.PANEL, fg=theme.FAINT, font=theme.font(11),
                 anchor="w").pack(anchor="w")
        theme.FlatButton(right, "Delete", lambda: self.delete_pose(name), kind="quiet",
                         size=11, pad=(10, 4)).pack(side="right", padx=(6, 0))
        theme.FlatButton(right, "Assign", lambda: self.bind_pose(name), kind="ghost",
                         size=11, pad=(10, 4)).pack(side="right", padx=6)

    # ---- actions ---------------------------------------------------------
    def set_enabled(self, ident: str, value: bool) -> None:
        b = self.app.bindings.get(ident)
        if b:
            b.enabled = value
            self.app.save_bindings()
            self._show_problems()

    def change(self, ident: str) -> None:
        b = self.app.bindings.get(ident)
        if not b:
            return
        current = b.actions[0] if b.actions else None
        action = ActionDialog(self, "Change what this does",
                              trigger_label(b.trigger, self.app.library), current).show()
        if action is not None:
            b.actions = [action]
            self.app.save_bindings()
            self.rebuild()

    def delete(self, ident: str) -> None:
        self.app.bindings.remove(ident)
        self.app.save_bindings()
        self.rebuild()

    def restore(self) -> None:
        self.app.bindings.restore_defaults()
        self.app.save_bindings()
        self.rebuild()

    def add_binding(self, preset: str | None = None) -> None:
        dlg = _TriggerDialog(self, self.app, preset)
        picked = dlg.show()
        if picked is None:
            return
        key, action = picked
        b = Binding(f"u{abs(hash((key, id(action)))) % 10 ** 6}", Trigger(key), [action])
        self.app.bindings.add(b)
        self.app.save_bindings()
        self.rebuild()

    def record_pose(self) -> None:
        pose = PoseRecorderDialog(self, self.app.runtime, self.app.library).show()
        if pose is None:
            return
        action = ActionDialog(self, "What should it do?",
                              f"When AirMouse sees '{pose.label}', it will:").show()
        if action is not None:
            b = Binding(f"p{pose.name}", Trigger(f"pose:{pose.name}"), [action],
                        label=f"Your gesture: {pose.label}")
            self.app.bindings.add(b)
            self.app.save_bindings()
        self.rebuild()

    def record_sequence(self) -> None:
        got = SequenceRecorderDialog(self, self.app.runtime, self.app.bindings).show()
        if got is None:
            return
        poses, action = got
        b = self.app.bindings.new_sequence_binding(poses, [action])
        self.app.bindings.add(b)
        self.app.save_bindings()
        self.rebuild()

    def bind_pose(self, name: str) -> None:
        pose = self.app.library.poses[name]
        action = ActionDialog(self, "What should it do?",
                              f"When AirMouse sees '{pose.label}', it will:").show()
        if action is None:
            return
        existing = self.app.bindings.for_key(f"pose:{name}")
        if existing:
            existing[0].actions = [action]
        else:
            self.app.bindings.add(Binding(f"p{name}", Trigger(f"pose:{name}"), [action],
                                          label=f"Your gesture: {pose.label}"))
        self.app.save_bindings()
        self.rebuild()

    def delete_pose(self, name: str) -> None:
        label = self.app.library.poses[name].label
        if not messagebox.askyesno(
                "Delete hand shape",
                f"Delete '{label}'? This removes the recording and anything bound to it, "
                "including sequences that use it.", parent=self):
            return
        self.app.library.remove(name)
        self.app.library.save()
        for b in list(self.app.bindings):
            if b.trigger.key == f"pose:{name}" or name in b.trigger.poses:
                self.app.bindings.remove(b.ident)
        self.app.save_bindings()
        self.rebuild()


class _TriggerDialog(ActionDialog):
    """Pick a trigger as well as an action."""

    def __init__(self, parent, app, preset: str | None = None):
        super().__init__(parent, "Assign a gesture",
                         "Choose a gesture and what it should do.")
        self.app = app
        holder = tk.Frame(self, bg=theme.BG)
        holder.pack(fill="x", padx=24, pady=(0, 4), before=self.error)
        tk.Label(holder, text="When I do", bg=theme.BG, fg=theme.MUTED,
                 font=theme.font(11, "bold")).pack(anchor="w")
        options = list(ASSIGNABLE_TRIGGERS) + [f"pose:{n}" for n in app.library.names()]
        self._map = {}
        for key in options:
            self._map[trigger_label(Trigger(key), app.library)] = key
        labels = list(self._map)
        self.trigger_var = tk.StringVar(value=preset or labels[0])
        menu = tk.OptionMenu(holder, self.trigger_var, *labels)
        menu.configure(bg=theme.PANEL_HI, fg=theme.TEXT, highlightthickness=0, bd=0,
                       font=theme.font(12), anchor="w")
        menu["menu"].configure(bg=theme.PANEL_HI, fg=theme.TEXT, font=theme.font(12))
        menu.pack(fill="x", pady=(4, 0))

    def _save(self) -> None:
        from ..engine.actions import validate as validate_action
        action = self.editor.get_action()
        err = validate_action(action)
        if err:
            self.error.configure(text=err)
            return
        self.result = (self._map[self.trigger_var.get()], action)
        self.close()


# ---------------------------------------------------------------------------

#: Settings categories: (key, title in the side list, one-line description).
SETTINGS_SECTIONS = [
    ("pointer", "Pointer", "How the cursor follows your hand."),
    ("clicking", "Click & drag", "How pinches become clicks and drags."),
    ("scrolling", "Scrolling", "The two-finger scroll gesture."),
    ("custom", "Custom gestures", "How your recorded shapes and sequences are matched."),
    ("camera", "Camera", "Which camera AirMouse watches, and how."),
    ("permissions", "Permissions", "What macOS has to allow."),
]

#: Fresh defaults, for each section's reset button.
DEFAULTS = {"camera": CameraSettings(), "pointer": PointerSettings(),
            "gestures": GestureSettings()}


class SettingsPage(Page):
    """Settings grouped into categories, picked from a list on the left."""

    def __init__(self, app):
        super().__init__(app)
        nav = tk.Frame(self, bg=theme.BG, width=176)
        nav.pack(side="left", fill="y", padx=(0, 18))
        nav.pack_propagate(False)
        tk.Label(nav, text="Settings", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(18, "bold")).pack(anchor="w", pady=(0, 12))
        self._nav: dict[str, theme.NavItem] = {}
        for key, title, _ in SETTINGS_SECTIONS:
            item = theme.NavItem(nav, title, lambda k=key: self.select(k), bg=theme.BG)
            item.pack(fill="x", pady=(0, 3))
            self._nav[key] = item
        tk.Label(nav, text="Changes apply immediately and are saved automatically.",
                 bg=theme.BG, fg=theme.FAINT, font=theme.font(10), wraplength=160,
                 justify="left").pack(side="bottom", anchor="w")

        self.scroll = ScrollFrame(self)
        self.scroll.pack(side="left", fill="both", expand=True)
        self.section = "pointer"
        self._edges_open = False
        self._cameras: list[int] | None = None
        self.region_sliders: list[theme.Slider] = []

    def on_show(self) -> None:
        self.select(self.section)

    def select(self, key: str) -> None:
        self.section = key
        for k, item in self._nav.items():
            item.set_selected(k == key)
        body = self.scroll.inner
        for w in body.winfo_children():
            w.destroy()
        self.scroll.canvas.yview_moveto(0)
        _, title, blurb = next(s for s in SETTINGS_SECTIONS if s[0] == key)
        tk.Label(body, text=title, bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(16, "bold")).pack(anchor="w")
        tk.Label(body, text=blurb, bg=theme.BG, fg=theme.MUTED,
                 font=theme.font(11)).pack(anchor="w", pady=(0, 8))
        getattr(self, f"_build_{key}")(body)

    # ---- building blocks -------------------------------------------------
    def _group(self, body, title: str, subtitle: str = "") -> tk.Frame:
        card = theme.Card(body, title, subtitle)
        card.pack(fill="x", pady=6, padx=(0, 4))
        inner = tk.Frame(card, bg=theme.PANEL)
        inner.pack(fill="x", padx=16, pady=(8, 14))
        return inner

    def _slider(self, parent, label: str, lo: float, hi: float, group: str, field: str,
                fmt: str, resolution: float = 0.01, hint: str = "",
                command=None) -> theme.Slider:
        value = getattr(getattr(self.app.settings, group), field)
        slider = theme.Slider(parent, label, lo, hi, value, command or self._set(group, field),
                              fmt, hint=hint, resolution=resolution)
        slider.pack(fill="x", pady=6)
        return slider

    def _toggle(self, parent, label: str, value: bool, command, hint: str = "") -> None:
        row = tk.Frame(parent, bg=theme.PANEL)
        row.pack(fill="x", pady=6)
        text = tk.Frame(row, bg=theme.PANEL)
        text.pack(side="left", fill="x", expand=True)
        tk.Label(text, text=label, bg=theme.PANEL, fg=theme.TEXT,
                 font=theme.font(12)).pack(anchor="w")
        if hint:
            tk.Label(text, text=hint, bg=theme.PANEL, fg=theme.FAINT, font=theme.font(10),
                     wraplength=420, justify="left").pack(anchor="w")
        theme.Toggle(row, value, command, bg=theme.PANEL).pack(side="right", anchor="n")

    def _reset(self, body, fields: list[tuple[str, str]]) -> None:
        def reset() -> None:
            for group, name in fields:
                default = getattr(DEFAULTS[group], name)
                setattr(getattr(self.app.settings, group), name,
                        list(default) if isinstance(default, list) else default)
            self.app.settings_changed()
            self.select(self.section)
        theme.FlatButton(body, "Reset this section", reset, kind="quiet", size=11,
                         pad=(10, 4)).pack(anchor="w", pady=(10, 4))

    def _set(self, group: str, field: str):
        def apply(value: float) -> None:
            target = getattr(self.app.settings, group)
            cur = getattr(target, field)
            setattr(target, field, int(value) if isinstance(cur, int) else float(value))
            self.app.settings_changed()
        return apply

    # ---- Pointer ---------------------------------------------------------
    def _build_pointer(self, body) -> None:
        g = self._group(body, "Speed")
        self._slider(g, "Fine-aim speed", 0.15, 1.0, "pointer", "fine_gain", "{:.2f}×",
                     0.05, "Cursor speed for slow, careful movements. Lower is steadier "
                           "near buttons. Fast movements always follow your hand 1:1.")
        self._slider(g, "Precision mode speed", 0.1, 1.0, "pointer", "precision_factor",
                     "{:.2f}×", hint="Cursor speed while index and pinky are up. "
                                          "Lower is finer.")

        g = self._group(body, "Steadiness")
        self._slider(g, "Hold still", 2.0, 40.0, "pointer", "deadzone_px", "{:.0f} px", 1.0,
                     "How still the cursor sits while you aim. Higher is calmer but needs "
                     "a bigger movement to start.")
        self._slider(g, "Smoothing", 0.3, 3.0, "pointer", "smoothing_mincutoff", "{:.2f}",
                     hint="Lower is smoother, higher is more immediate.")

        g = self._group(body, "Tracking area", "the part of the camera frame mapped to your screen")
        row = tk.Frame(g, bg=theme.PANEL)
        row.pack(fill="x", pady=(0, 8))
        theme.FlatButton(row, "Calibrate reach", self._calibrate_reach,
                         kind="primary").pack(side="left")
        self.region_note = tk.Label(row, text="", bg=theme.PANEL, fg=theme.MUTED,
                                    font=theme.font(11))
        self.region_note.pack(side="left", padx=12)
        self._show_region()
        self._toggle(g, "Follow my hand", self.app.settings.pointer.follow_hand, self._set_follow,
                     "The area moves with your hand and shrinks as you sit farther back. "
                     "Turn off to keep it fixed where it is set below.")
        edges = theme.Disclosure(g, "Adjust edges by hand", self._edges_open,
                                 lambda v: setattr(self, "_edges_open", v))
        edges.pack(fill="x")
        self.region_sliders = []
        for i, name in enumerate(("Left", "Top", "Right", "Bottom")):
            sl = theme.Slider(edges.body, f"{name} edge", 0.0, 1.0,
                              self.app.settings.pointer.region[i], self._set_region(i), "{:.2f}")
            sl.pack(fill="x", pady=4)
            self.region_sliders.append(sl)

        self._reset(body, [("pointer", f) for f in (
            "fine_gain", "precision_factor", "deadzone_px", "smoothing_mincutoff", "region",
            "region_palm", "follow_hand")])

    def _show_region(self) -> None:
        left, top, right, bottom = self.app.settings.pointer.region
        self.region_note.configure(
            text=f"Using {right - left:.0%} × {bottom - top:.0%} of the camera frame")

    def _set_follow(self, on: bool) -> None:
        self.app.settings.pointer.follow_hand = bool(on)
        self.app.settings_changed()

    def _calibrate_reach(self) -> None:
        from .reach import ReachDialog
        self.app.set_control(False)
        ReachDialog(self.app, self._apply_reach)

    def _apply_reach(self, region, palm: float) -> None:
        self.app.settings.pointer.region = region
        self.app.settings.pointer.region_palm = round(palm, 4)
        self.app.settings_changed()
        if self.section == "pointer" and self.winfo_ismapped():
            for slider, value in zip(self.region_sliders, region):
                slider.set_value(value)
            self._show_region()

    def _set_region(self, index: int):
        def apply(value: float) -> None:
            self.app.settings.pointer.region[index] = float(value)
            self._show_region()
            self.app.settings_changed()
        return apply

    # ---- Click & drag ----------------------------------------------------
    def _build_clicking(self, body) -> None:
        g = self._group(body, "Pinch", "Thresholds use the measured gap in palm lengths.")
        PinchControls(g, self.app).pack(fill="x")

        g = self._group(body, "Dragging")
        self._slider(g, "Move to start a drag", 0.1, 1.5, "gestures", "drag_move_hand",
                     "{:.2f} hands", 0.05,
                     "Hand travel that turns a pinch into a drag, in palm lengths, so it "
                     "works the same near or far from the camera. Lower starts drags sooner.")
        self._slider(g, "Or hold still for", 0, 3000, "gestures", "click_max_ms", "{:.0f} ms",
                     50, "At zero, only movement starts a drag. Raise it to also start a "
                         "drag from a pinch held still this long.")

        self._reset(body, [("gestures", f) for f in (
            "pinch_on", "pinch_off", "pinch_zero", "drag_move_hand", "click_max_ms")])

    # ---- Scrolling -------------------------------------------------------
    def _build_scrolling(self, body) -> None:
        g = self._group(body, "Speed and direction")
        self._slider(g, "Scroll speed", 300, 4000, "gestures", "scroll_speed", "{:.0f}", 100)
        self._toggle(g, "Reverse direction", self.app.settings.gestures.scroll_invert_y,
                     self._set_scroll_invert,
                     "Off: fingers up scrolls up. On: fingers up scrolls down.")
        self._reset(body, [("gestures", f) for f in (
            "scroll_speed", "scroll_invert_x", "scroll_invert_y")])

    def _set_scroll_invert(self, value: bool) -> None:
        self.app.settings.gestures.scroll_invert_x = value
        self.app.settings.gestures.scroll_invert_y = value
        self.app.settings_changed()

    # ---- Custom gestures -------------------------------------------------
    def _build_custom(self, body) -> None:
        g = self._group(body, "Recorded hand shapes")
        self._slider(g, "Match strictness", 0.4, 0.9, "gestures", "custom_pose_threshold",
                     "{:.2f}", hint="Higher means your recorded shapes must match more "
                                    "exactly. Lower it if they are missed; raise it if "
                                    "they fire by accident.")
        g = self._group(body, "Pose sequences")
        self._slider(g, "Hold each pose", 150, 1200, "gestures", "sequence_step_ms",
                     "{:.0f} ms", 10, "How long each shape in a sequence must be held "
                                      "before the next one counts.")
        row = tk.Frame(body, bg=theme.BG)
        row.pack(fill="x")
        self._reset(row, [("gestures", f) for f in (
            "custom_pose_threshold", "sequence_step_ms")])
        theme.FlatButton(row, "Manage gestures", lambda: self.app.show("gestures"),
                         kind="ghost", size=11, pad=(10, 4)).pack(anchor="w")

    # ---- Camera ----------------------------------------------------------
    def _build_camera(self, body) -> None:
        s = self.app.settings.camera
        g = self._group(body, "Input")
        row = tk.Frame(g, bg=theme.PANEL)
        row.pack(fill="x", pady=4)
        tk.Label(row, text="Device", bg=theme.PANEL, fg=theme.TEXT,
                 font=theme.font(12)).pack(side="left")
        choices = sorted(set(self._cameras or range(4)) | {s.index})
        labels = {f"Camera {i}": i for i in choices}
        self.cam_var = tk.StringVar(value=f"Camera {s.index}")
        menu = tk.OptionMenu(row, self.cam_var, *labels,
                             command=lambda v: self._cam_changed(labels[v]))
        menu.configure(bg=theme.PANEL_HI, fg=theme.TEXT, highlightthickness=0, bd=0,
                       font=theme.font(12))
        menu["menu"].configure(bg=theme.PANEL_HI, fg=theme.TEXT)
        menu.pack(side="left", padx=10)
        theme.FlatButton(row, "Find cameras", self._detect, kind="quiet",
                         size=11, pad=(10, 4)).pack(side="left")
        if self._cameras is not None:
            note = (f"Found {len(self._cameras)}: only those are listed."
                    if self._cameras else
                    "No cameras responded. Check Camera in Permissions.")
            tk.Label(g, text=note, bg=theme.PANEL, fg=theme.FAINT,
                     font=theme.font(10)).pack(anchor="w")
        self._toggle(g, "Mirror the picture", s.mirror, self._set_mirror,
                     "Selfie view, so moving your hand right moves the cursor right.")

    def _set_mirror(self, value: bool) -> None:
        self.app.settings.camera.mirror = value
        self.app.settings_changed()
        self.app.restart_runtime()

    def _cam_changed(self, index: int) -> None:
        self.app.settings.camera.index = index
        self.app.settings_changed()
        self.app.restart_runtime()

    def _detect(self) -> None:
        self.update_idletasks()
        self._cameras = list_cameras(4)
        self.select("camera")

    # ---- Permissions -----------------------------------------------------
    def _build_permissions(self, body) -> None:
        self.perm_body = self._group(body, "macOS permissions", "asked for once")
        self.refresh_permissions()

    def refresh_permissions(self) -> None:
        for w in self.perm_body.winfo_children():
            w.destroy()
        tk.Label(self.perm_body, text=f"Running as {permissions.host_app()}",
                 bg=theme.PANEL, fg=theme.FAINT, font=theme.font(10)).pack(anchor="w", pady=(0, 8))
        for p in permissions.check_all():
            row = tk.Frame(self.perm_body, bg=theme.PANEL)
            row.pack(fill="x", pady=4)
            theme.Badge(row, "granted" if p.granted else "needed",
                        theme.GOOD if p.granted else theme.WARN).pack(side="left")
            tk.Label(row, text=p.name, bg=theme.PANEL, fg=theme.TEXT,
                     font=theme.font(12, "bold")).pack(side="left", padx=8)
            tk.Label(row, text=p.required_for, bg=theme.PANEL, fg=theme.MUTED,
                     font=theme.font(11)).pack(side="left")
            if not p.granted:
                theme.FlatButton(row, "Open Settings",
                                 lambda k=p.key: permissions.open_settings(k),
                                 kind="ghost", size=11, pad=(10, 4)).pack(side="right")
                if p.can_prompt:
                    theme.FlatButton(row, "Request access", self._request_camera,
                                     kind="primary", size=11,
                                     pad=(10, 4)).pack(side="right", padx=6)
                tk.Label(self.perm_body, text=p.how, bg=theme.PANEL, fg=theme.FAINT,
                         font=theme.font(10), wraplength=560,
                         justify="left").pack(anchor="w", padx=4)
        tk.Label(self.perm_body,
                 text="After granting a permission, quit and relaunch AirMouse - macOS only "
                      "re-reads these when the process starts.",
                 bg=theme.PANEL, fg=theme.FAINT, font=theme.font(10),
                 wraplength=560, justify="left").pack(anchor="w", pady=(10, 0))
        theme.FlatButton(self.perm_body, "Re-check", self.refresh_permissions,
                         kind="quiet", size=11, pad=(10, 4)).pack(anchor="w", pady=8)

    def _request_camera(self) -> None:
        """Ask macOS for the camera prompt, then pick the answer up on the UI thread."""
        permissions.request_camera_access()
        self.after(1200, self._after_camera_prompt)

    def _after_camera_prompt(self) -> None:
        if self.section == "permissions" and self.perm_body.winfo_exists():
            self.refresh_permissions()
        if permissions.check_camera() and not self.app.runtime.started:
            self.app.restart_runtime()


# ---------------------------------------------------------------------------

class HelpPage(Page):
    def __init__(self, app):
        super().__init__(app)
        scroll = ScrollFrame(self)
        scroll.pack(fill="both", expand=True)
        body = scroll.inner

        tk.Label(body, text="Help", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(18, "bold")).pack(anchor="w", pady=(0, 12))

        howto = theme.Card(body, "How it works")
        howto.pack(fill="x", pady=6)
        hb = tk.Frame(howto, bg=theme.PANEL)
        hb.pack(fill="x", padx=16, pady=14)
        for title, text in [
            ("Move", "Aim with your index finger: tilt it and your palm can stay still. Slow movements are scaled down for "
                     "fine aiming; a quick sweep reaches any edge. Near a button, the cursor "
                     "snaps onto it, and holds still while you pinch."),
            ("Click", "Touch your thumb and index finger together. The click lands where the "
                      "cursor was just before your fingers moved. Two quick pinches is a "
                      "double click; thumb to middle finger is a right click."),
            ("Drag", "Pinch with thumb and index, then move while holding to drag or select. "
                     "Open your fingers to release."),
            ("Move window", "Aim at a window’s title bar. Touch thumb, index and middle fingertips "
                            "together, then move your hand. Open your fingers to drop the window."),
            ("Scroll", "Raise your middle finger next to your index and the cursor holds still. "
                       "Keep the two fingers together and point up or down to scroll; tilt "
                       "further to go faster. Spread them apart to stop."),
            ("Reposition", "Make a fist to park the cursor, move your hand somewhere "
                           "comfortable, then open up again - like lifting a mouse."),
            ("Switch desktop", "Open your hand and wave it sideways. Bring it back a little slower "
                               "than you wave to go again the same way."),
            ("This window", "In the AirMouse window your hand works without taking control: point, "
                            "pinch and scroll. The rest of the Mac needs Take control."),
            ("Record", "Record screen, or Control-Option-S anywhere, starts and stops a recording. "
                       "Files go to Movies > AirMouse, without sound."),
            ("Fine aim", "Index and pinky up slows the cursor right down."),
            ("Your own", "Record new hand shapes or pose sequences from + New on the "
                         "Gestures page and bind them to any shortcut, app, or command."),
        ]:
            r = tk.Frame(hb, bg=theme.PANEL)
            r.pack(fill="x", pady=4)
            tk.Label(r, text=title, bg=theme.PANEL, fg=theme.ACCENT,
                     font=theme.font(12, "bold"), width=12, anchor="nw").pack(side="left")
            tk.Label(r, text=text, bg=theme.PANEL, fg=theme.MUTED, font=theme.font(11),
                     wraplength=640, justify="left", anchor="w").pack(side="left", fill="x")

        safety = theme.Card(body, "If it gets away from you")
        safety.pack(fill="x", pady=6)
        sb = tk.Frame(safety, bg=theme.PANEL)
        sb.pack(fill="x", padx=16, pady=14)
        tk.Label(sb, text="Press Esc at any time to release control instantly. Taking your "
                          "hand out of view also stops the cursor and releases any held "
                          "mouse button.",
                 bg=theme.PANEL, fg=theme.MUTED, font=theme.font(11),
                 wraplength=680, justify="left").pack(anchor="w")

        trouble = theme.Card(body, "Camera or cursor not working?")
        trouble.pack(fill="x", pady=6)
        tb = tk.Frame(trouble, bg=theme.PANEL)
        tb.pack(fill="x", padx=16, pady=14)
        tk.Label(tb, text="AirMouse needs Camera and Accessibility permission. Check them "
                          "under Settings, then Permissions.",
                 bg=theme.PANEL, fg=theme.MUTED, font=theme.font(11),
                 wraplength=680, justify="left").pack(anchor="w")
        theme.FlatButton(tb, "Open Permissions",
                         lambda: self.app.open_settings("permissions"),
                         kind="ghost", size=11, pad=(10, 4)).pack(anchor="w", pady=(8, 0))

        tk.Label(body, text=f"Config and recordings live in {self.app.home}",
                 bg=theme.BG, fg=theme.FAINT, font=theme.font(10)).pack(anchor="w", pady=12)
