"""Wrapper around the MediaPipe hand landmarker."""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .. import config
from . import features as F

# MediaPipe is chatty on stderr about delegates and feedback tensors.
os.environ.setdefault("GLOG_minloglevel", "2")


def ensure_model(progress=None) -> Path:
    """Path to the landmarker model, downloading it on first run."""
    path = config.model_path()
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    config.ensure_home()
    if progress:
        progress("Downloading hand tracking model (7.5 MB)...")
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(config.MODEL_URL, timeout=60) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.replace(path)
    if progress:
        progress("Model ready.")
    return path


class HandTracker:
    """Detects hands and returns them as `HandFeatures`, best hand first."""

    def __init__(
        self,
        max_hands: int = 1,
        detection_confidence: float = 0.5,
        tracking_confidence: float = 0.5,
        mirrored_input: bool = True,
        model: Path | None = None,
    ):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        self._vision = vision
        self.mirrored_input = mirrored_input
        model_path = str(model or ensure_model())
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int,
               window: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> list[F.HandFeatures]:
        """Hands in the frame, or in the (x, y, size) part of it given by ``window``.

        Positions are always fractions of the whole frame.
        """
        import mediapipe as mp

        # VIDEO mode requires strictly increasing timestamps.
        if timestamp_ms <= self._last_ms:
            timestamp_ms = self._last_ms + 1
        self._last_ms = timestamp_ms

        left, top, size = window
        if size < 1.0:
            h, w = frame_bgr.shape[:2]
            x, y = round(left * w), round(top * h)
            frame_bgr = np.ascontiguousarray(
                frame_bgr[y:y + round(size * h), x:x + round(size * w)])
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        hands: list[F.HandFeatures] = []
        for i, lms in enumerate(result.hand_landmarks):
            pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float64)
            if size < 1.0:
                pts = pts * size + np.array([left, top, 0.0])
            label, score = "Unknown", 1.0
            if i < len(result.handedness) and result.handedness[i]:
                cat = result.handedness[i][0]
                label, score = cat.category_name, float(cat.score)
                if self.mirrored_input:
                    # The detector assumes an unmirrored image, so a selfie-view
                    # frame makes it report the opposite hand.
                    label = {"Left": "Right", "Right": "Left"}.get(label, label)
            try:
                hands.append(F.extract(pts, label, score))
            except ValueError:
                continue
        hands.sort(key=lambda h: h.score, reverse=True)
        return hands

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
