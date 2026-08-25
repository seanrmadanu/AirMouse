"""Palette, fonts and the handful of custom widgets the UI is built from.

macOS Tk ignores background colours on native buttons, so anything that needs
to look styled is assembled from frames and labels here.
"""
from __future__ import annotations

import tkinter as tk
from typing import Callable

BG = "#16181d"
PANEL = "#1e2128"
PANEL_HI = "#262a33"
BORDER = "#2f3440"
TEXT = "#e8eaed"
MUTED = "#98a1b0"
FAINT = "#6b7383"
ACCENT = "#4c8dff"
ACCENT_DIM = "#2e5fb0"
GOOD = "#3ddc97"
WARN = "#ffb454"
BAD = "#ff5c5c"

FAMILY = "SF Pro Text"
MONO = "SF Mono"


def font(size: int = 13, weight: str = "normal", mono: bool = False) -> tuple:
    return ((MONO if mono else FAMILY), size, weight)


def available_font(root: tk.Misc) -> None:
    """Fall back gracefully if the preferred families are missing."""
    global FAMILY, MONO
    import tkinter.font as tkfont
    families = set(tkfont.families(root))
    for cand in (FAMILY, "Helvetica Neue", "Helvetica", "Arial"):
        if cand in families:
            FAMILY = cand
            break
    for cand in (MONO, "Menlo", "Monaco", "Courier"):
        if cand in families:
            MONO = cand
            break


class FlatButton(tk.Frame):
    """A clickable, themed button that behaves the same on every platform."""

    STYLES = {
        "primary": (ACCENT, "#ffffff", "#5f9bff"),
        "ghost": (PANEL_HI, TEXT, BORDER),
        "danger": (BAD, "#ffffff", "#ff7a7a"),
        "good": (GOOD, "#10231b", "#5ce8ad"),
        "quiet": (PANEL, MUTED, PANEL_HI),
    }

    def __init__(self, parent, text: str, command: Callable | None = None,
                 kind: str = "ghost", width: int | None = None, size: int = 13,
                 pad: tuple[int, int] = (14, 8), **kw):
        bg, fg, hover = self.STYLES.get(kind, self.STYLES["ghost"])
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, **kw)
        self._bg, self._fg, self._hover = bg, fg, hover
        self._enabled = True
        self.command = command
        self.label = tk.Label(self, text=text, bg=bg, fg=fg, font=font(size, "bold"),
                              padx=pad[0], pady=pad[1])
        if width:
            self.label.configure(width=width)
        self.label.pack(fill="both", expand=True)
        for w in (self, self.label):
            w.bind("<Button-1>", self._click)
            w.bind("<Enter>", self._enter)
            w.bind("<Leave>", self._leave)
            w.configure(cursor="pointinghand")

    def _click(self, _evt=None):
        if self._enabled and self.command:
            self.command()

    def _enter(self, _evt=None):
        if self._enabled:
            self.configure(bg=self._hover)
            self.label.configure(bg=self._hover)

    def _leave(self, _evt=None):
        if self._enabled:
            self.configure(bg=self._bg)
            self.label.configure(bg=self._bg)

    def set_text(self, text: str) -> None:
        self.label.configure(text=text)

    def set_kind(self, kind: str) -> None:
        bg, fg, hover = self.STYLES.get(kind, self.STYLES["ghost"])
        self._bg, self._fg, self._hover = bg, fg, hover
        self.configure(bg=bg)
        self.label.configure(bg=bg, fg=fg)

    def set_enabled(self, on: bool) -> None:
        self._enabled = on
        self.label.configure(fg=self._fg if on else FAINT)
        self.configure(cursor="pointinghand" if on else "arrow")


class Card(tk.Frame):
    """A bordered panel with an optional title."""

    def __init__(self, parent, title: str = "", subtitle: str = "", **kw):
        super().__init__(parent, bg=PANEL, highlightbackground=BORDER,
                         highlightthickness=1, bd=0, **kw)
        self.body = self
        if title:
            head = tk.Frame(self, bg=PANEL)
            head.pack(fill="x", padx=16, pady=(14, 0))
            tk.Label(head, text=title, bg=PANEL, fg=TEXT,
                     font=font(14, "bold")).pack(side="left")
            if subtitle:
                tk.Label(head, text=subtitle, bg=PANEL, fg=MUTED,
                         font=font(11)).pack(side="left", padx=(10, 0))


class Badge(tk.Label):
    def __init__(self, parent, text: str = "", color: str = MUTED, **kw):
        super().__init__(parent, text=text, bg=PANEL_HI, fg=color,
                         font=font(11, "bold"), padx=8, pady=3, **kw)

    def set(self, text: str, color: str = MUTED) -> None:
        self.configure(text=text, fg=color)


class Toggle(tk.Frame):
    """A small on/off switch."""

    def __init__(self, parent, value: bool = False,
                 command: Callable[[bool], None] | None = None, bg: str = PANEL):
        super().__init__(parent, bg=bg, cursor="pointinghand")
        self.value = value
        self.command = command
        self.canvas = tk.Canvas(self, width=42, height=24, bg=bg,
                                highlightthickness=0, bd=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._toggle)
        self.bind("<Button-1>", self._toggle)
        self._draw()

    def _draw(self) -> None:
        c = self.canvas
        c.delete("all")
        track = ACCENT if self.value else BORDER
        c.create_oval(1, 2, 21, 22, fill=track, outline=track)
        c.create_oval(20, 2, 40, 22, fill=track, outline=track)
        c.create_rectangle(11, 2, 31, 22, fill=track, outline=track)
        x = 29 if self.value else 11
        c.create_oval(x - 9, 4, x + 9, 20, fill="#ffffff", outline="#ffffff")

    def _toggle(self, _evt=None) -> None:
        self.set(not self.value)
        if self.command:
            self.command(self.value)

    def set(self, value: bool) -> None:
        self.value = bool(value)
        self._draw()


class Slider(tk.Frame):
    """Labelled slider with a live numeric readout."""

    def __init__(self, parent, label: str, lo: float, hi: float, value: float,
                 command: Callable[[float], None] | None = None,
                 fmt: str = "{:.2f}", hint: str = "", resolution: float = 0.01):
        super().__init__(parent, bg=PANEL)
        self.command = command
        self.fmt = fmt
        top = tk.Frame(self, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text=label, bg=PANEL, fg=TEXT, font=font(12)).pack(side="left")
        self.readout = tk.Label(top, text=fmt.format(value), bg=PANEL, fg=ACCENT,
                                font=font(12, "bold"))
        self.readout.pack(side="right")
        self.var = tk.DoubleVar(value=value)
        self.scale = tk.Scale(
            self, from_=lo, to=hi, resolution=resolution, orient="horizontal",
            variable=self.var, showvalue=False, command=self._changed,
            bg=PANEL, fg=TEXT, troughcolor=BG, highlightthickness=0, bd=0,
            sliderrelief="flat", activebackground=ACCENT, length=240,
        )
        self.scale.pack(fill="x", pady=(2, 0))
        if hint:
            tk.Label(self, text=hint, bg=PANEL, fg=FAINT, font=font(10),
                     wraplength=320, justify="left").pack(anchor="w")

    def _changed(self, _v) -> None:
        v = float(self.var.get())
        self.readout.configure(text=self.fmt.format(v))
        if self.command:
            self.command(v)


def hsep(parent, pad: int = 10) -> tk.Frame:
    f = tk.Frame(parent, bg=BORDER, height=1)
    f.pack(fill="x", pady=pad)
    return f
