"""Live camera preview with the hand skeleton drawn over it."""
from __future__ import annotations

import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

from ..engine.engine import EngineStatus
from ..vision.features import (
    CONNECTIONS, INDEX_TIP, MCPS, THUMB_TIP, TIPS,
)
from . import theme


def _bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


SKELETON = _bgr(theme.ACCENT)
JOINT = (255, 255, 255)
REGION = _bgr(theme.FAINT)
GOOD = _bgr(theme.GOOD)
INK = _bgr(theme.BG)
WARN = _bgr(theme.WARN)


class CameraPreview(tk.Frame):
    """Shows the camera feed, the tracked hand, and the active pointing region."""

    def __init__(self, parent, width: int = 480, height: int = 360,
                 show_region: bool = True, **kw):
        super().__init__(parent, bg=theme.BG, **kw)
        self.show_region = show_region
        self.region = [0.22, 0.18, 0.78, 0.72]
        self.canvas = tk.Canvas(self, width=width, height=height, bg=theme.BG,
                                highlightthickness=1, highlightbackground=theme.BORDER, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._center_placeholder)
        self._photo: ImageTk.PhotoImage | None = None
        self._image_id = self.canvas.create_image(0, 0, anchor="nw")
        self._placeholder = self.canvas.create_text(
            width // 2, height // 2, text="Camera off", fill=theme.FAINT,
            font=theme.font(14), justify="center",
        )

    def _center_placeholder(self, event) -> None:
        self.canvas.coords(self._placeholder, event.width // 2, event.height // 2)

    def set_placeholder(self, text: str) -> None:
        self.canvas.itemconfigure(self._placeholder, text=text, state="normal")
        self.canvas.itemconfigure(self._image_id, state="hidden")

    def update_frame(self, frame: np.ndarray | None, status: EngineStatus) -> None:
        if frame is None:
            return
        self.canvas.itemconfigure(self._placeholder, state="hidden")
        self.canvas.itemconfigure(self._image_id, state="normal")

        img = self._annotate(frame, status)
        h, w = img.shape[:2]
        view_w = max(1, self.canvas.winfo_width() - 2)
        view_h = max(1, self.canvas.winfo_height() - 2)
        scale = min(view_w / w, view_h / h)
        if scale != 1.0:
            img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.itemconfigure(self._image_id, image=self._photo)
        self.canvas.coords(
            self._image_id,
            max(0, (view_w - self._photo.width()) // 2),
            max(0, (view_h - self._photo.height()) // 2),
        )

    # ---- drawing ---------------------------------------------------------
    def _annotate(self, frame: np.ndarray, status: EngineStatus) -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]

        if self.show_region:
            x0, y0, x1, y1 = self.region
            cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)),
                          REGION, 1, cv2.LINE_AA)
            cv2.putText(img, "active area", (int(x0 * w) + 6, int(y0 * h) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, REGION, 1, cv2.LINE_AA)

        lm = status.landmarks
        if lm is None:
            cv2.putText(img, "Show your hand to the camera", (14, h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
            return img

        pts = [(int(p[0] * w), int(p[1] * h)) for p in lm]
        colour = GOOD if status.control_enabled else SKELETON
        for a, b in CONNECTIONS:
            cv2.line(img, pts[a], pts[b], INK, 4, cv2.LINE_AA)
            cv2.line(img, pts[a], pts[b], colour, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            r = 5 if i in TIPS else 3
            cv2.circle(img, p, r + 1, INK, -1, cv2.LINE_AA)
            cv2.circle(img, p, r, JOINT, -1, cv2.LINE_AA)
        for i in MCPS:
            cv2.circle(img, pts[i], 3, colour, -1, cv2.LINE_AA)

        # Pinch indicator: the gap that becomes a click.
        feat = status.features
        if feat is not None:
            gap = status.pinch_display_distance
            close = status.pinch_pending
            cv2.line(img, pts[THUMB_TIP], pts[INDEX_TIP],
                     GOOD if close else WARN, 2 if close else 1, cv2.LINE_AA)
            mid = ((pts[THUMB_TIP][0] + pts[INDEX_TIP][0]) // 2,
                   (pts[THUMB_TIP][1] + pts[INDEX_TIP][1]) // 2)
            cv2.putText(img, f"{gap:.2f}", (mid[0] + 8, mid[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        GOOD if close else WARN, 1, cv2.LINE_AA)

        if self.show_region:
            x, y = pts[INDEX_TIP]
            edge = x < 14 or y < 14 or x >= w - 14 or y >= h - 14
            center = (int(np.clip(x, 13, w-14)), int(np.clip(y, 13, h-14)))
            cv2.circle(img, center, 11, (20, 20, 20), 5, cv2.LINE_AA)
            cv2.circle(img, center, 11, WARN if edge else JOINT, 2, cv2.LINE_AA)
            if edge:
                cv2.putText(img, "Fingertip at camera edge", (14, h-16),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, WARN, 2, cv2.LINE_AA)
        return img
