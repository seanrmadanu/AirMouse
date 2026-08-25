"""Guided dialogs for recording gestures and choosing what they do."""
from __future__ import annotations

import re
import tkinter as tk
from typing import Callable

import numpy as np

from ..engine.actions import REGISTRY, Action, ParamSpec, validate as validate_action
from ..vision import poses as P
from ..vision.library import MIN_SAMPLES, TARGET_SAMPLES, RecordedPose, sample_quality
from . import theme
from .preview import CameraPreview


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return s or "gesture"


class Dialog(tk.Toplevel):
    """Modal window with the app's look."""

    def __init__(self, parent, title: str, width: int = 640, height: int = 620):
        super().__init__(parent, bg=theme.BG)
        self.title(title)
        self.configure(bg=theme.BG)
        self.resizable(False, False)
        self.transient(parent.winfo_toplevel())
        self.result = None
        px = parent.winfo_toplevel().winfo_rootx()
        py = parent.winfo_toplevel().winfo_rooty()
        self.geometry(f"{width}x{height}+{px + 90}+{py + 50}")
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        self._closed = False

    def show(self):
        self.grab_set()
        self.wait_window()
        return self.result

    def cancel(self, _evt=None):
        self.result = None
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self.grab_release()
            except tk.TclError:
                pass
            self.destroy()


# ---------------------------------------------------------------------------
# Action picker
# ---------------------------------------------------------------------------

class ActionEditor(tk.Frame):
    """Pick an action type and fill in whatever parameters it needs."""

    def __init__(self, parent, action: Action | None = None, bg: str = theme.PANEL):
        super().__init__(parent, bg=bg)
        self.bg = bg
        self._param_vars: dict[str, tk.Variable] = {}

        by_cat: dict[str, list] = {}
        for spec in REGISTRY.values():
            by_cat.setdefault(spec.category, []).append(spec)
        self._choices: list[tuple[str, str]] = []
        for cat in ("Mouse", "Keyboard", "Pointer", "System", "AirMouse"):
            for spec in sorted(by_cat.get(cat, []), key=lambda s: s.label):
                self._choices.append((f"{cat}  -  {spec.label}", spec.type))

        current = action.type if action else "mouse.click"
        label = next((lbl for lbl, t in self._choices if t == current), self._choices[0][0])
        self.var = tk.StringVar(value=label)

        tk.Label(self, text="Do this", bg=bg, fg=theme.MUTED,
                 font=theme.font(11, "bold")).pack(anchor="w")
        menu = tk.OptionMenu(self, self.var, *[c[0] for c in self._choices],
                             command=lambda _v: self._rebuild())
        menu.configure(bg=theme.PANEL_HI, fg=theme.TEXT, activebackground=theme.BORDER,
                       highlightthickness=0, bd=0, font=theme.font(12), anchor="w")
        menu["menu"].configure(bg=theme.PANEL_HI, fg=theme.TEXT, font=theme.font(12))
        menu.pack(fill="x", pady=(4, 8))

        self.params_frame = tk.Frame(self, bg=bg)
        self.params_frame.pack(fill="x")
        self.hint = tk.Label(self, text="", bg=bg, fg=theme.FAINT, font=theme.font(10),
                             wraplength=460, justify="left")
        self.hint.pack(anchor="w", pady=(4, 0))
        self._initial = action
        self._rebuild()

    @property
    def action_type(self) -> str:
        label = self.var.get()
        return next(t for lbl, t in self._choices if lbl == label)

    def _rebuild(self) -> None:
        for w in self.params_frame.winfo_children():
            w.destroy()
        self._param_vars.clear()
        spec = REGISTRY[self.action_type]
        self.hint.configure(text=spec.description or "")
        for p in spec.params:
            row = tk.Frame(self.params_frame, bg=self.bg)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=p.label or p.name, bg=self.bg, fg=theme.MUTED,
                     font=theme.font(11), width=14, anchor="w").pack(side="left")
            initial = p.default
            if self._initial is not None and self._initial.type == self.action_type:
                initial = self._initial.params.get(p.name, p.default)
            var = tk.StringVar(value=str(initial))
            entry = tk.Entry(row, textvariable=var, bg=theme.BG, fg=theme.TEXT,
                             insertbackground=theme.TEXT, relief="flat",
                             font=theme.font(12, mono=(p.kind == "shortcut")))
            entry.pack(side="left", fill="x", expand=True, ipady=4)
            self._param_vars[p.name] = var
            if p.kind == "shortcut":
                tk.Label(self.params_frame, text="e.g. cmd+c, cmd+shift+4, ctrl+up",
                         bg=self.bg, fg=theme.FAINT, font=theme.font(10)).pack(anchor="w")

    def get_action(self) -> Action:
        spec = REGISTRY[self.action_type]
        params: dict = {}
        for p in spec.params:
            raw = self._param_vars[p.name].get()
            if p.kind == "int":
                try:
                    params[p.name] = int(float(raw))
                except ValueError:
                    params[p.name] = p.default
            elif p.kind == "float":
                try:
                    params[p.name] = float(raw)
                except ValueError:
                    params[p.name] = p.default
            else:
                params[p.name] = raw
        return Action(self.action_type, params)


class ActionDialog(Dialog):
    """Choose the action a gesture should perform."""

    def __init__(self, parent, title: str, subtitle: str, action: Action | None = None):
        super().__init__(parent, title, 520, 380)
        tk.Label(self, text=title, bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(18, "bold")).pack(anchor="w", padx=24, pady=(22, 2))
        tk.Label(self, text=subtitle, bg=theme.BG, fg=theme.MUTED, font=theme.font(12),
                 wraplength=460, justify="left").pack(anchor="w", padx=24, pady=(0, 14))

        card = theme.Card(self)
        card.pack(fill="x", padx=24)
        self.editor = ActionEditor(card, action)
        self.editor.pack(fill="x", padx=16, pady=16)

        self.error = tk.Label(self, text="", bg=theme.BG, fg=theme.BAD, font=theme.font(11),
                              wraplength=460, justify="left")
        self.error.pack(anchor="w", padx=24, pady=(8, 0))

        row = tk.Frame(self, bg=theme.BG)
        row.pack(side="bottom", fill="x", padx=24, pady=18)
        theme.FlatButton(row, "Cancel", self.cancel, kind="quiet").pack(side="right")
        theme.FlatButton(row, "Save", self._save, kind="primary").pack(side="right", padx=(0, 8))

    def _save(self) -> None:
        action = self.editor.get_action()
        err = validate_action(action)
        if err:
            self.error.configure(text=err)
            return
        self.result = action
        self.close()


# ---------------------------------------------------------------------------
# Pose recorder
# ---------------------------------------------------------------------------

class PoseRecorderDialog(Dialog):
    """Teach AirMouse a new hand shape by holding it in front of the camera."""

    def __init__(self, parent, runtime, library):
        super().__init__(parent, "Record a gesture", 620, 690)
        self.runtime = runtime
        self.library = library
        self.samples: list[np.ndarray] = []
        self.phase = "idle"          # idle -> counting -> capturing -> done
        self._count_from = 0.0
        self._latest = None
        self._orientation_weight = 0.30

        tk.Label(self, text="Record a gesture", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(19, "bold")).pack(anchor="w", padx=24, pady=(20, 2))
        tk.Label(self, text="Hold a hand shape steady and AirMouse will learn it. "
                            "Pick something you would not make by accident.",
                 bg=theme.BG, fg=theme.MUTED, font=theme.font(12),
                 wraplength=560, justify="left").pack(anchor="w", padx=24, pady=(0, 12))

        row = tk.Frame(self, bg=theme.BG)
        row.pack(fill="x", padx=24)
        tk.Label(row, text="Name", bg=theme.BG, fg=theme.MUTED,
                 font=theme.font(11, "bold"), width=8, anchor="w").pack(side="left")
        self.name_var = tk.StringVar(value="")
        entry = tk.Entry(row, textvariable=self.name_var, bg=theme.PANEL, fg=theme.TEXT,
                         insertbackground=theme.TEXT, relief="flat", font=theme.font(13))
        entry.pack(side="left", fill="x", expand=True, ipady=5)
        entry.focus_set()

        self.preview = CameraPreview(self, 520, 300, show_region=False)
        self.preview.pack(padx=24, pady=14)

        self.status = tk.Label(self, text="Type a name, then press Start recording.",
                               bg=theme.BG, fg=theme.MUTED, font=theme.font(13),
                               wraplength=560, justify="left")
        self.status.pack(anchor="w", padx=24)

        bar_wrap = tk.Frame(self, bg=theme.BORDER, height=8)
        bar_wrap.pack(fill="x", padx=24, pady=(10, 4))
        bar_wrap.pack_propagate(False)
        self.bar = tk.Frame(bar_wrap, bg=theme.ACCENT, height=8)
        self.bar.place(x=0, y=0, relwidth=0.0, relheight=1.0)

        self.detail = tk.Label(self, text="", bg=theme.BG, fg=theme.FAINT,
                               font=theme.font(11), wraplength=560, justify="left")
        self.detail.pack(anchor="w", padx=24)

        buttons = tk.Frame(self, bg=theme.BG)
        buttons.pack(side="bottom", fill="x", padx=24, pady=18)
        theme.FlatButton(buttons, "Cancel", self.cancel, kind="quiet").pack(side="right")
        self.save_btn = theme.FlatButton(buttons, "Save gesture", self._save, kind="primary")
        self.save_btn.pack(side="right", padx=(0, 8))
        self.save_btn.set_enabled(False)
        self.start_btn = theme.FlatButton(buttons, "Start recording", self._start, kind="good")
        self.start_btn.pack(side="left")

        self.runtime.sample_sink = self._on_sample
        self.after(33, self._tick)

    # ---- capture ---------------------------------------------------------
    def _on_sample(self, feat) -> None:
        self._latest = feat
        if self.phase == "capturing" and len(self.samples) < TARGET_SAMPLES:
            self.samples.append(feat.descriptor(self._orientation_weight))

    def _start(self) -> None:
        if not self.name_var.get().strip():
            self.status.configure(text="Give the gesture a name first.", fg=theme.WARN)
            return
        self.samples.clear()
        self.phase = "counting"
        self._count_from = self._now()
        self.save_btn.set_enabled(False)
        self.start_btn.set_text("Restart")

    def _now(self) -> float:
        import time
        return time.perf_counter()

    def _tick(self) -> None:
        if self._closed:
            return
        snap = self.runtime.snapshot()
        self.preview.update_frame(snap.frame, snap.status)
        if snap.frame is None:
            self.preview.set_placeholder("Camera not running.\nStart AirMouse first.")

        if self.phase == "counting":
            left = 3.0 - (self._now() - self._count_from)
            if left > 0:
                self.status.configure(text=f"Get into position... {int(left) + 1}", fg=theme.WARN)
                self._set_bar(0.0)
            else:
                self.phase = "capturing"
        elif self.phase == "capturing":
            n = len(self.samples)
            self._set_bar(n / TARGET_SAMPLES)
            if not snap.status.tracking:
                self.status.configure(text="Hand lost - bring it back into view.", fg=theme.BAD)
            else:
                self.status.configure(text=f"Hold it steady... {n}/{TARGET_SAMPLES}", fg=theme.GOOD)
            if n >= TARGET_SAMPLES:
                self._finish()
        self.after(33, self._tick)

    def _set_bar(self, frac: float) -> None:
        self.bar.place_configure(relwidth=max(0.0, min(1.0, frac)))

    def _finish(self) -> None:
        self.phase = "done"
        arr = np.stack(self.samples)
        quality = sample_quality(arr)
        notes = []
        if quality < 0.35:
            notes.append("Your hand moved a lot while recording - the gesture will be "
                         "recognised loosely. Re-record holding steadier for a tighter match.")
        clash = self._resembles_builtin()
        if clash:
            notes.append(f"This looks a lot like the built-in '{clash}' gesture, "
                         f"so it will take over from it.")
        near = self.library.nearest(self._latest) if self._latest is not None else None
        if near and near[1] > 0.72:
            notes.append(f"It is also close to your existing gesture '{near[0]}'. "
                         f"They may be confused for each other.")
        self.status.configure(
            text=f"Captured. Steadiness {quality * 100:.0f}%.",
            fg=theme.GOOD if quality >= 0.35 else theme.WARN,
        )
        self.detail.configure(text="  ".join(notes))
        self.save_btn.set_enabled(True)

    def _resembles_builtin(self) -> str | None:
        if self._latest is None:
            return None
        match = P.classify(self._latest)
        return match.label if match.name != "none" and match.confidence > 0.75 else None

    def _save(self) -> None:
        if len(self.samples) < MIN_SAMPLES:
            self.status.configure(text="Not enough samples yet.", fg=theme.WARN)
            return
        label = self.name_var.get().strip()
        name = slugify(label)
        if name in self.library:
            name = f"{name}_{len(self.library) + 1}"
        pose = RecordedPose(name=name, label=label, samples=np.stack(self.samples),
                            orientation_weight=self._orientation_weight)
        self.library.add(pose)
        self.library.save()
        self.result = pose
        self.close()

    def close(self) -> None:
        self.runtime.sample_sink = None
        super().close()


# ---------------------------------------------------------------------------
# Sequence recorder
# ---------------------------------------------------------------------------

class SequenceRecorderDialog(Dialog):
    """Record an ordered run of poses to use like a keyboard shortcut."""

    def __init__(self, parent, runtime, bindings):
        super().__init__(parent, "Record a gesture shortcut", 620, 660)
        self.runtime = runtime
        self.bindings = bindings
        self.recording = False

        tk.Label(self, text="Record a gesture shortcut", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(19, "bold")).pack(anchor="w", padx=24, pady=(20, 2))
        tk.Label(self, text="Perform two or more poses in a row, holding each one for a "
                            "moment. AirMouse will run your action when it sees that exact "
                            "run again - like a keyboard chord.",
                 bg=theme.BG, fg=theme.MUTED, font=theme.font(12),
                 wraplength=560, justify="left").pack(anchor="w", padx=24, pady=(0, 12))

        self.preview = CameraPreview(self, 520, 290, show_region=False)
        self.preview.pack(padx=24)

        self.chain = tk.Label(self, text="- - -", bg=theme.BG, fg=theme.ACCENT,
                              font=theme.font(17, "bold"))
        self.chain.pack(anchor="w", padx=24, pady=(14, 2))
        self.status = tk.Label(self, text="Press Start, then perform your poses.",
                               bg=theme.BG, fg=theme.MUTED, font=theme.font(12),
                               wraplength=560, justify="left")
        self.status.pack(anchor="w", padx=24)
        self.problem = tk.Label(self, text="", bg=theme.BG, fg=theme.WARN,
                                font=theme.font(11), wraplength=560, justify="left")
        self.problem.pack(anchor="w", padx=24, pady=(6, 0))

        buttons = tk.Frame(self, bg=theme.BG)
        buttons.pack(side="bottom", fill="x", padx=24, pady=18)
        theme.FlatButton(buttons, "Cancel", self.cancel, kind="quiet").pack(side="right")
        self.next_btn = theme.FlatButton(buttons, "Choose action", self._next, kind="primary")
        self.next_btn.pack(side="right", padx=(0, 8))
        self.next_btn.set_enabled(False)
        self.start_btn = theme.FlatButton(buttons, "Start", self._toggle, kind="good")
        self.start_btn.pack(side="left")

        self.after(33, self._tick)

    def _toggle(self) -> None:
        if self.recording:
            self.recording = False
            self.runtime.engine.stop_sequence_recording()
            self.start_btn.set_text("Start over")
        else:
            self.recording = True
            self.runtime.engine.start_sequence_recording()
            self.start_btn.set_text("Stop")
            self.next_btn.set_enabled(False)
            self.problem.configure(text="")

    def _poses(self) -> tuple[str, ...]:
        rec = self.runtime.engine.recorder
        return tuple(rec.poses) if rec else ()

    def _tick(self) -> None:
        if self._closed:
            return
        snap = self.runtime.snapshot()
        self.preview.update_frame(snap.frame, snap.status)
        if snap.frame is None:
            self.preview.set_placeholder("Camera not running.\nStart AirMouse first.")

        poses = self._poses() or getattr(self, "_frozen", ())
        self.chain.configure(text="  ->  ".join(P.LABELS.get(p, p) for p in poses) or "- - -")
        if self.recording:
            current = snap.status.pose_label or "nothing yet"
            self.status.configure(
                text=f"Seeing: {current}.  Hold each pose for about half a second.",
                fg=theme.GOOD if snap.status.tracking else theme.WARN)
            if len(poses) >= 2:
                self.next_btn.set_enabled(True)
                self._frozen = poses
        self.after(33, self._tick)

    def _next(self) -> None:
        poses = self._poses() or getattr(self, "_frozen", ())
        problem = self.bindings.check_new_sequence(poses)
        if problem:
            self.problem.configure(text=problem)
            return
        self.recording = False
        self.runtime.engine.stop_sequence_recording()
        label = " then ".join(P.LABELS.get(p, p) for p in poses)
        action = ActionDialog(self, "What should this do?",
                              f"When you perform {label}, AirMouse will:").show()
        if action is None:
            return
        self.result = (poses, action)
        self.close()

    def close(self) -> None:
        try:
            self.runtime.engine.stop_sequence_recording()
        except Exception:
            pass
        super().close()
