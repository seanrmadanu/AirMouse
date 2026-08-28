"""The four screens of the AirMouse window."""
from __future__ import annotations

import tkinter as tk

from .. import permissions
from ..engine.actions import Action
from ..engine.bindings import Binding, Trigger
from ..vision import poses as P
from ..vision.camera import list_cameras
from . import theme
from .preview import CameraPreview
from .recorder import ActionDialog, PoseRecorderDialog, SequenceRecorderDialog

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
    if key.startswith("seq:"):
        return "  ->  ".join(P.LABELS.get(p, p.replace("_", " ").title())
                             for p in trigger.poses)
    return key


class ScrollFrame(tk.Frame):
    """A vertically scrollable container."""

    def __init__(self, parent, bg: str = theme.BG, **kw):
        super().__init__(parent, bg=bg, **kw)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._resize)
        self.canvas.bind("<Configure>", self._stretch)
        self.canvas.bind_all("<MouseWheel>", self._wheel)

    def _resize(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _stretch(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)

    def _wheel(self, e):
        try:
            if self.canvas.winfo_ismapped():
                self.canvas.yview_scroll(-1 * int(e.delta), "units")
        except tk.TclError:
            pass


class Page(tk.Frame):
    def __init__(self, app, **kw):
        super().__init__(app.content, bg=theme.BG, **kw)
        self.app = app

    def on_show(self) -> None:
        pass

    def on_tick(self, snap) -> None:
        pass


# ---------------------------------------------------------------------------

class HomePage(Page):
    """Live view, the arm switch, and a cheat sheet that lights up as you move."""

    def __init__(self, app):
        super().__init__(app)
        left = tk.Frame(self, bg=theme.BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 16))

        self.preview = CameraPreview(left, 560, 420)
        self.preview.pack()

        strip = tk.Frame(left, bg=theme.BG)
        strip.pack(fill="x", pady=12)
        self.track_badge = theme.Badge(strip, "No camera", theme.FAINT)
        self.track_badge.pack(side="left")
        self.pose_badge = theme.Badge(strip, "-", theme.MUTED)
        self.pose_badge.pack(side="left", padx=6)
        self.mode_badge = theme.Badge(strip, "", theme.GOOD)
        self.fps_label = tk.Label(strip, text="", bg=theme.BG, fg=theme.FAINT,
                                  font=theme.font(11, mono=True))
        self.fps_label.pack(side="right")

        arm = tk.Frame(left, bg=theme.BG)
        arm.pack(fill="x")
        self.arm_btn = theme.FlatButton(arm, "Take control", self.app.toggle_control,
                                        kind="good", size=15, pad=(22, 12))
        self.arm_btn.pack(side="left")
        self.arm_hint = tk.Label(arm, text="AirMouse is watching but not moving your cursor.",
                                 bg=theme.BG, fg=theme.MUTED, font=theme.font(11),
                                 wraplength=300, justify="left")
        self.arm_hint.pack(side="left", padx=12)

        right = tk.Frame(self, bg=theme.BG, width=300)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        tk.Label(right, text="Your gestures", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(15, "bold")).pack(anchor="w", pady=(0, 8))
        self.cheat = ScrollFrame(right)
        self.cheat.pack(fill="both", expand=True)
        self._rows: dict[str, tuple] = {}
        self.build_cheatsheet()

    def build_cheatsheet(self) -> None:
        for w in self.cheat.inner.winfo_children():
            w.destroy()
        self._rows.clear()
        for b in self.app.bindings:
            if not b.enabled:
                continue
            row = tk.Frame(self.cheat.inner, bg=theme.PANEL, highlightbackground=theme.BORDER,
                           highlightthickness=1)
            row.pack(fill="x", pady=3)
            name = tk.Label(row, text=trigger_label(b.trigger, self.app.library),
                            bg=theme.PANEL, fg=theme.TEXT, font=theme.font(12, "bold"),
                            anchor="w", wraplength=260, justify="left")
            name.pack(anchor="w", padx=10, pady=(7, 0))
            desc = tk.Label(row, text=b.summary, bg=theme.PANEL, fg=theme.MUTED,
                            font=theme.font(11), anchor="w", wraplength=260, justify="left")
            desc.pack(anchor="w", padx=10, pady=(0, 7))
            self._rows[b.trigger.key] = (row, name, desc)

    def on_show(self) -> None:
        self.build_cheatsheet()
        self.preview.region = list(self.app.settings.pointer.region)

    def on_tick(self, snap) -> None:
        status = snap.status
        self.preview.region = list(self.app.settings.pointer.region)
        if snap.frame is None:
            self.preview.set_placeholder(
                self.app.runtime.error or "Camera off.\nPress Start on the Help page if this persists."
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
            self.track_badge.set("No hand", theme.WARN if self.app.runtime.started else theme.FAINT)
            self.pose_badge.set("-", theme.FAINT)

        if status.modes:
            self.mode_badge.set(" + ".join(m.upper() for m in status.modes), theme.GOOD)
            self.mode_badge.pack(side="left", padx=6)
        else:
            self.mode_badge.pack_forget()

        self.fps_label.configure(text=f"{snap.fps:4.1f} fps   {snap.detect_ms:4.1f} ms")

        on = status.control_enabled
        self.arm_btn.set_text("Release control" if on else "Take control")
        self.arm_btn.set_kind("danger" if on else "good")
        self.arm_hint.configure(
            text="AirMouse is driving your cursor. Press Esc to release instantly."
            if on else "AirMouse is watching but not moving your cursor."
        )

        active = set(status.modes)
        for b in self.app.bindings:
            entry = self._rows.get(b.trigger.key)
            if not entry:
                continue
            row, name, desc = entry
            lit = (b.mode in active) if b.mode else (b.trigger.key.startswith(f"pose:{status.pose}"))
            bg = theme.PANEL_HI if lit else theme.PANEL
            row.configure(bg=bg, highlightbackground=theme.ACCENT if lit else theme.BORDER)
            name.configure(bg=bg)
            desc.configure(bg=bg)


# ---------------------------------------------------------------------------

class GesturesPage(Page):
    """Everything bindable, in one table, plus the two recorders."""

    def __init__(self, app):
        super().__init__(app)
        head = tk.Frame(self, bg=theme.BG)
        head.pack(fill="x", pady=(0, 12))
        tk.Label(head, text="Gestures and what they do", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(18, "bold")).pack(side="left")
        theme.FlatButton(head, "+ Record a gesture", self.record_pose,
                         kind="primary").pack(side="right")
        theme.FlatButton(head, "+ Record a shortcut", self.record_sequence,
                         kind="ghost").pack(side="right", padx=8)
        theme.FlatButton(head, "Add binding", self.add_binding,
                         kind="quiet").pack(side="right", padx=8)

        self.warnings = tk.Label(self, text="", bg=theme.BG, fg=theme.WARN,
                                 font=theme.font(11), wraplength=820, justify="left")
        self.warnings.pack(anchor="w", pady=(0, 8))

        self.list = ScrollFrame(self)
        self.list.pack(fill="both", expand=True)

        foot = tk.Frame(self, bg=theme.BG)
        foot.pack(fill="x", pady=(10, 0))
        theme.FlatButton(foot, "Restore default gestures", self.restore,
                         kind="quiet").pack(side="left")

    def on_show(self) -> None:
        self.rebuild()

    def rebuild(self) -> None:
        for w in self.list.inner.winfo_children():
            w.destroy()
        problems = self.app.bindings.problems()
        self.warnings.configure(text="\n".join(problems[:4]) if problems else "")

        self._section("Built in")
        for b in self.app.bindings:
            if b.builtin:
                self._row(b)
        custom = [b for b in self.app.bindings if not b.builtin]
        self._section("Yours" if custom else "Yours - nothing yet")
        if not custom:
            tk.Label(self.list.inner,
                     text="Record a gesture to teach AirMouse a new hand shape, or record a "
                          "shortcut to bind a run of poses to an action.",
                     bg=theme.BG, fg=theme.FAINT, font=theme.font(11),
                     wraplength=800, justify="left").pack(anchor="w", padx=4, pady=(0, 8))
        for b in custom:
            self._row(b)

        pose_lib = self.app.library
        if len(pose_lib):
            self._section("Gestures you taught AirMouse")
            for name in pose_lib.names():
                pose = pose_lib.poses[name]
                row = tk.Frame(self.list.inner, bg=theme.PANEL,
                               highlightbackground=theme.BORDER, highlightthickness=1)
                row.pack(fill="x", pady=3)
                tk.Label(row, text=pose.label, bg=theme.PANEL, fg=theme.TEXT,
                         font=theme.font(13, "bold")).pack(side="left", padx=12, pady=9)
                tk.Label(row, text=f"{len(pose.samples)} samples", bg=theme.PANEL,
                         fg=theme.FAINT, font=theme.font(11)).pack(side="left")
                theme.FlatButton(row, "Delete", lambda n=name: self.delete_pose(n),
                                 kind="quiet", size=11, pad=(10, 4)).pack(side="right", padx=8)
                theme.FlatButton(row, "Bind to action", lambda n=name: self.bind_pose(n),
                                 kind="ghost", size=11, pad=(10, 4)).pack(side="right")

    def _section(self, title: str) -> None:
        tk.Label(self.list.inner, text=title.upper(), bg=theme.BG, fg=theme.FAINT,
                 font=theme.font(10, "bold")).pack(anchor="w", pady=(12, 4), padx=2)

    def _row(self, b: Binding) -> None:
        row = tk.Frame(self.list.inner, bg=theme.PANEL, highlightbackground=theme.BORDER,
                       highlightthickness=1)
        row.pack(fill="x", pady=3)
        left = tk.Frame(row, bg=theme.PANEL)
        left.pack(side="left", fill="x", expand=True, padx=12, pady=8)
        tk.Label(left, text=trigger_label(b.trigger, self.app.library), bg=theme.PANEL,
                 fg=theme.TEXT if b.enabled else theme.FAINT,
                 font=theme.font(13, "bold"), anchor="w").pack(anchor="w")
        tk.Label(left, text=b.summary, bg=theme.PANEL, fg=theme.MUTED,
                 font=theme.font(11), anchor="w").pack(anchor="w")
        if b.label and b.label != b.summary:
            tk.Label(left, text=b.label, bg=theme.PANEL, fg=theme.FAINT,
                     font=theme.font(10), anchor="w", wraplength=620,
                     justify="left").pack(anchor="w")

        right = tk.Frame(row, bg=theme.PANEL)
        right.pack(side="right", padx=10)
        if not b.builtin:
            theme.FlatButton(right, "Delete", lambda i=b.ident: self.delete(i),
                             kind="quiet", size=11, pad=(10, 4)).pack(side="right", padx=(6, 0))
        theme.FlatButton(right, "Change", lambda i=b.ident: self.change(i),
                         kind="ghost", size=11, pad=(10, 4)).pack(side="right", padx=6)
        theme.Toggle(right, b.enabled, lambda v, i=b.ident: self.set_enabled(i, v),
                     bg=theme.PANEL).pack(side="right")

    # ---- actions ---------------------------------------------------------
    def set_enabled(self, ident: str, value: bool) -> None:
        b = self.app.bindings.get(ident)
        if b:
            b.enabled = value
            self.app.save_bindings()
            self.warnings.configure(text="\n".join(self.app.bindings.problems()[:4]))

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
        super().__init__(parent, "Add a binding",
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

class SettingsPage(Page):
    def __init__(self, app):
        super().__init__(app)
        s = self.app.settings
        scroll = ScrollFrame(self)
        scroll.pack(fill="both", expand=True)
        body = scroll.inner

        tk.Label(body, text="Settings", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(18, "bold")).pack(anchor="w", pady=(0, 12))

        cam = theme.Card(body, "Camera")
        cam.pack(fill="x", pady=6)
        inner = tk.Frame(cam, bg=theme.PANEL)
        inner.pack(fill="x", padx=16, pady=14)
        row = tk.Frame(inner, bg=theme.PANEL)
        row.pack(fill="x", pady=4)
        tk.Label(row, text="Device", bg=theme.PANEL, fg=theme.TEXT,
                 font=theme.font(12)).pack(side="left")
        self.cam_var = tk.StringVar(value=str(s.camera.index))
        self.cam_menu = tk.OptionMenu(row, self.cam_var, *[str(i) for i in range(4)],
                                      command=lambda _v: self._cam_changed())
        self.cam_menu.configure(bg=theme.PANEL_HI, fg=theme.TEXT, highlightthickness=0,
                                bd=0, font=theme.font(12))
        self.cam_menu["menu"].configure(bg=theme.PANEL_HI, fg=theme.TEXT)
        self.cam_menu.pack(side="left", padx=10)
        theme.FlatButton(row, "Detect cameras", self._detect, kind="quiet",
                         size=11, pad=(10, 4)).pack(side="left")
        self.cam_note = tk.Label(inner, text="", bg=theme.PANEL, fg=theme.FAINT,
                                 font=theme.font(10))
        self.cam_note.pack(anchor="w")

        mirror = tk.Frame(inner, bg=theme.PANEL)
        mirror.pack(fill="x", pady=(10, 0))
        tk.Label(mirror, text="Mirror the picture (selfie view)", bg=theme.PANEL,
                 fg=theme.TEXT, font=theme.font(12)).pack(side="left")
        theme.Toggle(mirror, s.camera.mirror, self._set_mirror,
                     bg=theme.PANEL).pack(side="right")

        feel = theme.Card(body, "Cursor feel")
        feel.pack(fill="x", pady=6)
        fi = tk.Frame(feel, bg=theme.PANEL)
        fi.pack(fill="x", padx=16, pady=14)
        theme.Slider(fi, "Steadiness", 2.0, 40.0, s.pointer.deadzone_px,
                     self._set("pointer", "deadzone_px"), "{:.0f} px", resolution=1.0,
                     hint="How still the cursor sits while you aim. Higher is calmer but "
                          "needs a bigger movement to start.").pack(fill="x", pady=6)
        theme.Slider(fi, "Smoothing", 0.3, 3.0, s.pointer.smoothing_mincutoff,
                     self._set("pointer", "smoothing_mincutoff"), "{:.2f}",
                     hint="Lower is smoother, higher is more immediate.").pack(fill="x", pady=6)
        theme.Slider(fi, "Precision mode speed", 0.1, 1.0, s.pointer.precision_factor,
                     self._set("pointer", "precision_factor"), "{:.2f}",
                     hint="How much the cursor slows in precision mode.").pack(fill="x", pady=6)
        theme.Slider(fi, "Scroll speed", 0.5, 10.0, s.gestures.scroll_gain,
                     self._set("gestures", "scroll_gain"), "{:.1f}",
                     resolution=0.1).pack(fill="x", pady=6)

        area = theme.Card(body, "Active area", "the part of the frame mapped to your screen")
        area.pack(fill="x", pady=6)
        ai = tk.Frame(area, bg=theme.PANEL)
        ai.pack(fill="x", padx=16, pady=14)
        self.region_sliders = []
        for i, (name, hint) in enumerate([
            ("Left", "smaller = start further left"), ("Top", ""),
            ("Right", ""), ("Bottom", "a wider area means less hand movement per pixel"),
        ]):
            sl = theme.Slider(ai, name, 0.0, 1.0, s.pointer.region[i],
                              self._set_region(i), "{:.2f}", hint=hint)
            sl.pack(fill="x", pady=4)
            self.region_sliders.append(sl)

        timing = theme.Card(body, "Gesture timing")
        timing.pack(fill="x", pady=6)
        ti = tk.Frame(timing, bg=theme.PANEL)
        ti.pack(fill="x", padx=16, pady=14)
        theme.Slider(ti, "Pinch closes at", 0.15, 0.7, s.gestures.pinch_on,
                     self._set("gestures", "pinch_on"), "{:.2f}",
                     hint="Smaller means your fingers must touch more definitely.").pack(fill="x", pady=6)
        theme.Slider(ti, "Move to start a drag", 0.1, 1.5, s.gestures.drag_move_hand,
                     self._set("gestures", "drag_move_hand"), "{:.2f} hands", resolution=0.05,
                     hint="Hand travel that turns a pinch into a drag, measured in palm "
                          "lengths so it works the same near or far from the camera. "
                          "Lower starts drags more eagerly.").pack(fill="x", pady=6)
        theme.Slider(ti, "Or hold still this long", 300, 3000, s.gestures.click_max_ms,
                     self._set("gestures", "click_max_ms"), "{:.0f} ms", resolution=50,
                     hint="A pinch held still longer than this arms a drag anyway. Raise it "
                          "if slow, deliberate pinches are turning into drags.").pack(fill="x", pady=6)
        theme.Slider(ti, "Hold each shortcut pose", 150, 1200, s.gestures.sequence_step_ms,
                     self._set("gestures", "sequence_step_ms"), "{:.0f} ms",
                     resolution=10).pack(fill="x", pady=6)
        theme.Slider(ti, "Custom gesture strictness", 0.4, 0.9,
                     s.gestures.custom_pose_threshold,
                     self._set("gestures", "custom_pose_threshold"), "{:.2f}",
                     hint="Higher means your recorded gestures must match more exactly.").pack(fill="x", pady=6)

        tk.Label(body, text="Changes apply immediately and are saved automatically.",
                 bg=theme.BG, fg=theme.FAINT, font=theme.font(10)).pack(anchor="w", pady=10)

    def _set(self, group: str, field: str):
        def apply(value: float) -> None:
            target = getattr(self.app.settings, group)
            cur = getattr(target, field)
            setattr(target, field, int(value) if isinstance(cur, int) else float(value))
            self.app.settings_changed()
        return apply

    def _set_region(self, index: int):
        def apply(value: float) -> None:
            self.app.settings.pointer.region[index] = float(value)
            self.app.settings_changed()
        return apply

    def _set_mirror(self, value: bool) -> None:
        self.app.settings.camera.mirror = value
        self.app.settings_changed()
        self.app.restart_runtime()

    def _cam_changed(self) -> None:
        try:
            self.app.settings.camera.index = int(self.cam_var.get())
        except ValueError:
            return
        self.app.settings_changed()
        self.app.restart_runtime()

    def _detect(self) -> None:
        self.cam_note.configure(text="Looking...")
        self.update_idletasks()
        found = list_cameras(4)
        self.cam_note.configure(
            text=f"Found camera indices: {found}" if found
            else "No cameras responded. Check Camera permission on the Help page."
        )


# ---------------------------------------------------------------------------

class HelpPage(Page):
    def __init__(self, app):
        super().__init__(app)
        scroll = ScrollFrame(self)
        scroll.pack(fill="both", expand=True)
        body = scroll.inner

        tk.Label(body, text="Setup and help", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(18, "bold")).pack(anchor="w", pady=(0, 12))

        self.perm_card = theme.Card(body, "Permissions", "macOS asks for these once")
        self.perm_card.pack(fill="x", pady=6)
        self.perm_body = tk.Frame(self.perm_card, bg=theme.PANEL)
        self.perm_body.pack(fill="x", padx=16, pady=14)

        howto = theme.Card(body, "How it works")
        howto.pack(fill="x", pady=6)
        hb = tk.Frame(howto, bg=theme.PANEL)
        hb.pack(fill="x", padx=16, pady=14)
        for title, text in [
            ("Move", "Your open hand steers the cursor. Only the middle of the frame is "
                     "mapped to the screen, so you never have to reach out of view."),
            ("Click", "Touch your thumb and index finger together. Two quick pinches is a "
                      "double click; thumb to middle finger is a right click."),
            ("Drag", "Pinch, keep holding, and move. Let go to drop."),
            ("Scroll", "Hold two fingers up and move your hand. The page follows your hand."),
            ("Reposition", "Make a fist to park the cursor, move your hand somewhere "
                           "comfortable, then open up again - like lifting a mouse."),
            ("Fine aim", "Index and pinky up slows the cursor right down."),
            ("Shortcuts", "Record a run of poses on the Gestures page and bind it to any "
                          "keyboard shortcut, app, or command."),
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

        tk.Label(body, text=f"Config and recordings live in {self.app.home}",
                 bg=theme.BG, fg=theme.FAINT, font=theme.font(10)).pack(anchor="w", pady=12)

    def on_show(self) -> None:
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
                         font=theme.font(10), wraplength=660,
                         justify="left").pack(anchor="w", padx=4)
        tk.Label(self.perm_body,
                 text="After granting a permission, quit and relaunch AirMouse - macOS only "
                      "re-reads these when the process starts.",
                 bg=theme.PANEL, fg=theme.FAINT, font=theme.font(10),
                 wraplength=660, justify="left").pack(anchor="w", pady=(10, 0))
        theme.FlatButton(self.perm_body, "Re-check", self.refresh_permissions,
                         kind="quiet", size=11, pad=(10, 4)).pack(anchor="w", pady=8)

    def _request_camera(self) -> None:
        """Ask macOS for the camera prompt, then pick the answer up on the UI thread."""
        permissions.request_camera_access()
        self.after(1200, self._after_camera_prompt)

    def _after_camera_prompt(self) -> None:
        self.refresh_permissions()
        if permissions.check_camera() and not self.app.runtime.started:
            self.app.restart_runtime()
