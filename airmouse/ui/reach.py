"""Fit comfortable hand reach to the main display, using the pointer's own anchor."""
import time
import tkinter as tk
from collections import deque

import numpy as np

from ..vision.features import anchor_point
from . import theme

TARGETS = ((.1, .1), (.9, .1), (.9, .9), (.1, .9), (.5, .5))


def fit_region(samples):
    points = np.array(samples, dtype=float)
    targets = np.array(TARGETS)
    if points.shape != targets.shape or not np.isfinite(points).all():
        raise ValueError("Tracking was incomplete.")
    # Fit each camera axis independently, matching ScreenMapper.to_screen.
    origin, span = [], []
    for observed, expected in zip(points.T, targets.T):
        slope, intercept = np.polyfit(expected, observed, 1)
        if slope < .12:
            raise ValueError("Use a wider reach and follow each dot in order.")
        origin.append(intercept)
        span.append(slope)
    region = np.r_[origin, np.add(origin, span)]
    if np.any(region < 0) or np.any(region > 1):
        raise ValueError("Keep your hand farther inside the camera view.")
    if np.max(np.abs((points - origin) / span - targets)) > .12:
        raise ValueError("The five positions did not line up consistently.")
    return region.tolist()


class ReachDialog(tk.Frame):
    def __init__(self, app, apply):
        super().__init__(app)
        self.app = app
        self.apply = apply
        self.points = []
        self.palms = []
        self.palm = 0.0
        self.recent = deque()
        self.last = app.runtime.snapshot()
        self.job = None
        self.previous_focus = app.focus_get()
        self.was_fullscreen = app.attributes("-fullscreen")
        self.place(x=0, y=0, relwidth=1, relheight=1)
        self.lift()
        app.attributes("-fullscreen", True)
        self.canvas = tk.Canvas(self, bg=theme.BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        controls = tk.Frame(self, bg=theme.BG)
        controls.place(relx=.5, rely=.92, anchor="center")
        theme.FlatButton(controls, "Record point", self.capture, kind="primary").pack(side="left", padx=5)
        theme.FlatButton(controls, "Cancel", self.close).pack(side="left", padx=5)
        self.canvas.bind("<ButtonRelease-1>", self.capture)
        self.message = ""
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.escape_binding = app.bind("<Escape>", lambda _: self.close(), add="+")
        self.canvas.bind("<KeyRelease-space>", self.capture)
        self.canvas.focus_set()
        self.draw()
        self.poll()

    def draw(self):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        x, y = TARGETS[len(self.points)]
        x, y = x*w, y*h
        c.create_oval(x-20, y-20, x+20, y+20, outline=theme.ACCENT, width=2)
        c.create_oval(x-8, y-8, x+8, y+8, fill=theme.ACCENT, outline="")
        c.create_oval(0, 0, 0, 0, tags="finger", outline=theme.GOOD, width=3, state="hidden")
        c.create_text(w/2, h*.70, text=f"Reach {len(self.points)+1} of 5",
                      fill=theme.TEXT, font=theme.font(19, "bold"))
        c.create_text(w/2, h*.77, width=w*.8, justify="center", fill=theme.TEXT,
                      text="The white ring follows where your index finger aims, which steers the cursor. "
                           "Reach comfortably toward the white dot.\n"
                           "The ring can fall short of the dot. Hold still, then click the dot or press Space.")
        c.create_text(w/2, h*.84, text=self.message, fill=theme.WARN, width=w*.8)

    def poll(self):
        now = time.monotonic()
        snap = self.app.runtime.snapshot()
        if snap is not self.last:
            self.last = snap
            feat = snap.status.features
            if feat is None:
                self.recent.clear()
            else:
                point = anchor_point(feat, self.app.settings.pointer.anchor)
                self.palm = float(feat.scale)
                self.recent.append((now, point, snap.status.handedness))
        while self.recent and now - self.recent[0][0] > .55:
            self.recent.popleft()
        c = self.canvas
        if self.recent and now - self.recent[-1][0] <= .15:
            tip = self.recent[-1][1]
            left, top, right, bottom = self.app.settings.pointer.region
            uv = np.clip((tip - [left, top]) / np.maximum([right-left, bottom-top], 1e-6), 0, 1)
            x, y = 10 + uv * np.maximum([c.winfo_width()-20, c.winfo_height()-20], 0)
            c.coords("finger", x-9, y-9, x+9, y+9)
            c.itemconfigure("finger", state="normal")
        else:
            c.itemconfigure("finger", state="hidden")
        self.job = self.after(25, self.poll)

    def capture(self, _event=None):
        now = time.monotonic()
        if (len(self.recent) < 5 or now - self.recent[-1][0] > .15
                or self.recent[-1][0] - self.recent[0][0] < .25):
            self.message = self.app.runtime.error or "Show your hand and hold still briefly."
        else:
            positions = np.array([p for _, p, _ in self.recent])
            if np.ptp(positions, axis=0).max() > .035 or len({h for _, _, h in self.recent}) > 1:
                self.message = "Hold one hand steady and try again."
            else:
                self.points.append(np.median(positions, axis=0))
                self.palms.append(self.palm)
                self.recent.clear()
                self.message = ""
                if len(self.points) == len(TARGETS):
                    try:
                        region = fit_region(self.points)
                    except ValueError as error:
                        self.points.clear()
                        self.palms.clear()
                        self.message = f"{error} Try the first dot again."
                    else:
                        self.apply(region, float(np.median(self.palms)))
                        self.close()
                        return
        self.draw()

    def close(self):
        if self.job is not None:
            self.after_cancel(self.job)
        self.app.unbind("<Escape>", self.escape_binding)
        self.app.attributes("-fullscreen", self.was_fullscreen)
        self.destroy()
        if self.previous_focus is not None and self.previous_focus.winfo_exists():
            self.previous_focus.focus_set()
