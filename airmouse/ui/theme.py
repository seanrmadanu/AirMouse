"""Palette, fonts and the handful of custom widgets the UI is built from.

macOS Tk ignores background colours on native buttons, so anything that needs
to look styled is assembled from frames and labels here.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

BG = "#101010"
PANEL = "#191919"
PANEL_HI = "#272727"
BORDER = "#3d3d3d"
TEXT = "#f5f5f5"
MUTED = "#bdbdbd"
FAINT = "#9b9b9b"
ACCENT = TEXT
ACCENT_DIM = "#656565"
GOOD = TEXT
WARN = MUTED
BAD = TEXT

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


def configure_controls(root: tk.Misc) -> None:
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure(
        "Air.Vertical.TScrollbar", background=ACCENT_DIM, troughcolor=BG,
        bordercolor=BG, lightcolor=BG, darkcolor=BG, arrowsize=9, gripcount=0,
    )
    style.layout("Air.Vertical.TScrollbar", [
        ("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
            ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"}),
        ]}),
    ])


class NavItem(tk.Label):
    """A navigation item with a persistent selected state and keyboard focus."""

    def __init__(self, parent, label: str, command: Callable, *, bg: str):
        super().__init__(parent, text=label, bg=bg, fg=MUTED, font=font(12),
                         anchor="w", padx=11, pady=7, cursor="pointinghand",
                         takefocus=True, highlightthickness=1,
                         highlightcolor=TEXT, highlightbackground=bg)
        self.base = bg
        self.selected = False
        self.snapped = False
        self.hovered = False
        self.bind("<Enter>", lambda _event: self._hover(True))
        self.bind("<Leave>", lambda _event: self._hover(False))
        for event in ("<Button-1>", "<Return>", "<space>"):
            self.bind(event, lambda _event: command())

    def _hover(self, on: bool) -> None:
        self.hovered = on
        self._render()

    def set_selected(self, on: bool) -> None:
        self.selected = on
        self._render()

    def set_snapped(self, on: bool) -> None:
        if self.snapped != on:
            self.snapped = on
            self._render()

    def _render(self) -> None:
        active = self.selected or self.hovered or self.snapped
        self.configure(bg=PANEL_HI if active else self.base,
                       fg=TEXT if active else MUTED,
                       highlightbackground=TEXT if self.snapped else self.base)


class FlatButton(tk.Frame):
    """A clickable, themed button that behaves the same on every platform."""

    STYLES = {
        "primary": (TEXT, BG, "#d7d7d7", TEXT),
        "ghost": (PANEL, TEXT, PANEL_HI, BORDER),
        "danger": (BG, TEXT, PANEL_HI, TEXT),
        "good": (TEXT, BG, "#d7d7d7", TEXT),
        "quiet": (PANEL, MUTED, PANEL_HI, PANEL),
    }

    def __init__(self, parent, text: str, command: Callable | None = None,
                 kind: str = "ghost", width: int | None = None, size: int = 13,
                 pad: tuple[int, int] = (12, 7), **kw):
        bg, fg, hover, border = self.STYLES.get(kind, self.STYLES["ghost"])
        super().__init__(parent, bg=bg, takefocus=True, highlightthickness=1,
                         highlightbackground=border, highlightcolor=TEXT, bd=0, **kw)
        self._bg, self._fg, self._hover = bg, fg, hover
        self._enabled = True
        self.command = command
        self.label = tk.Label(self, text=text, bg=bg, fg=fg, font=font(size, "bold"),
                              padx=pad[0], pady=pad[1])
        if width:
            self.label.configure(width=width)
        self.label.pack(fill="both", expand=True)
        self.bind("<space>", self._click)
        self.bind("<Return>", self._click)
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
        bg, fg, hover, border = self.STYLES.get(kind, self.STYLES["ghost"])
        self._bg, self._fg, self._hover = bg, fg, hover
        self.configure(bg=bg, highlightbackground=border)
        self.label.configure(bg=bg, fg=fg)

    def set_enabled(self, on: bool) -> None:
        self._enabled = on
        disabled_fg = ACCENT_DIM if self._fg == BG else FAINT
        self.label.configure(fg=self._fg if on else disabled_fg,
                             cursor="pointinghand" if on else "arrow")
        self.configure(cursor="pointinghand" if on else "arrow", takefocus=on)


class Card(tk.Frame):
    """A bordered panel with an optional title."""

    def __init__(self, parent, title: str = "", subtitle: str = "", **kw):
        super().__init__(parent, bg=PANEL, highlightbackground=BORDER,
                         highlightthickness=1, bd=0, **kw)
        self.body = self
        if title:
            head = tk.Frame(self, bg=PANEL)
            head.pack(fill="x", padx=16, pady=(12, 0))
            tk.Label(head, text=title, bg=PANEL, fg=TEXT,
                     font=font(13, "bold")).pack(anchor="w")
            if subtitle:
                tk.Label(head, text=subtitle, bg=PANEL, fg=MUTED,
                         font=font(11), justify="left", wraplength=520).pack(anchor="w", pady=(3, 0))


class Badge(tk.Label):
    def __init__(self, parent, text: str = "", color: str = MUTED, **kw):
        super().__init__(parent, text=text, bg=PANEL, fg=color,
                         font=font(11, "bold"), padx=7, pady=3, **kw)

    def set(self, text: str, color: str = MUTED) -> None:
        self.configure(text=text, fg=color)


class Toggle(tk.Frame):
    """A small on/off switch."""

    def __init__(self, parent, value: bool = False,
                 command: Callable[[bool], None] | None = None, bg: str = PANEL):
        super().__init__(parent, bg=bg, cursor="pointinghand", takefocus=True,
                         highlightbackground=bg, highlightcolor=TEXT, highlightthickness=1)
        self.value = value
        self.command = command
        self.canvas = tk.Canvas(self, width=42, height=24, bg=bg,
                                highlightthickness=0, bd=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._toggle)
        for event in ("<Button-1>", "<space>", "<Return>"):
            self.bind(event, self._toggle)
        self._draw()

    def _draw(self) -> None:
        c = self.canvas
        c.delete("all")
        track = ACCENT if self.value else BORDER
        c.create_oval(1, 2, 21, 22, fill=track, outline=track)
        c.create_oval(20, 2, 40, 22, fill=track, outline=track)
        c.create_rectangle(11, 2, 31, 22, fill=track, outline=track)
        x = 29 if self.value else 11
        c.create_oval(x - 9, 4, x + 9, 20, fill=BG if self.value else TEXT, outline=BG if self.value else TEXT)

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
            bg=ACCENT_DIM, fg=TEXT, troughcolor=PANEL_HI, highlightthickness=1,
            highlightbackground=PANEL, highlightcolor=TEXT, bd=0,
            sliderrelief="flat", activebackground=TEXT, length=240, width=13,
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

    def set_value(self, value: float) -> None:
        """Move the slider without firing its command."""
        self.var.set(value)
        self.readout.configure(text=self.fmt.format(value))


class Disclosure(tk.Frame):
    """A heading that shows or hides the controls packed into ``.body``."""

    def __init__(self, parent, title: str, open_: bool = False,
                 command: Callable[[bool], None] | None = None, bg: str = PANEL):
        super().__init__(parent, bg=bg)
        self.title = title
        self.open = open_
        self.command = command
        self.head = tk.Label(self, bg=bg, fg=MUTED, font=font(12, "bold"), anchor="w",
                             cursor="pointinghand", takefocus=True, highlightthickness=1,
                             highlightcolor=ACCENT, highlightbackground=bg)
        self.head.pack(fill="x")
        for event in ("<Button-1>", "<Return>", "<space>"):
            self.head.bind(event, self._toggle)
        self.body = tk.Frame(self, bg=bg)
        self._render()

    def _render(self) -> None:
        self.head.configure(text=("▾  " if self.open else "▸  ") + self.title)
        if self.open:
            self.body.pack(fill="x", pady=(6, 0))
        else:
            self.body.pack_forget()

    def _toggle(self, _evt=None) -> None:
        self.open = not self.open
        self._render()
        if self.command:
            self.command(self.open)


def hsep(parent, pad: int = 10) -> tk.Frame:
    f = tk.Frame(parent, bg=BORDER, height=1)
    f.pack(fill="x", pady=pad)
    return f
