"""Recognising hand shapes: built-in rules plus user-recorded custom poses."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import features as F

E, C, X = 1, 0, None   # expected finger state: extended, curled, don't-care


@dataclass(frozen=True)
class PoseRule:
    name: str
    label: str
    pattern: tuple            # 5 entries, thumb..pinky, each E / C / X
    hint: str = ""
    priority: float = 0.0     # nudges ties toward the more specific shape


#: Ordered so that the more specific shapes win ties.
BUILTIN_RULES: tuple[PoseRule, ...] = (
    PoseRule("open_palm", "Open palm", (E, E, E, E, E), "All five fingers spread", 0.05),
    PoseRule("fist", "Fist", (C, C, C, C, C), "Closed hand", 0.05),
    PoseRule("point", "Point", (C, E, C, C, C), "Index finger only", 0.04),
    PoseRule("peace", "Peace", (C, E, E, C, C), "Index + middle up", 0.04),
    PoseRule("three", "Three", (C, E, E, E, C), "Index, middle, ring", 0.02),
    PoseRule("four", "Four", (C, E, E, E, E), "Four fingers, thumb tucked", 0.02),
    PoseRule("gun", "Finger gun", (E, E, C, C, C), "Thumb + index, L shape", 0.03),
    PoseRule("horns", "Horns", (C, E, C, C, E), "Index + pinky", 0.03),
    PoseRule("shaka", "Shaka", (E, C, C, C, E), "Thumb + pinky", 0.03),
    PoseRule("pinky_up", "Pinky", (C, C, C, C, E), "Pinky only", 0.02),
    PoseRule("thumb_out", "Thumb out", (E, C, C, C, C), "Thumb only", 0.02),
)

#: Shapes recognised by geometry rather than by finger extension alone.
SPECIAL_POSES = ("pinch", "ok")

ALL_BUILTIN = tuple(r.name for r in BUILTIN_RULES) + SPECIAL_POSES

LABELS = {r.name: r.label for r in BUILTIN_RULES} | {
    "pinch": "Pinch", "ok": "OK sign",
    "thumbs_up": "Thumbs up", "thumbs_down": "Thumbs down",
}
HINTS = {r.name: r.hint for r in BUILTIN_RULES} | {
    "pinch": "Thumb and index tips together",
    "ok": "Thumb + index ring, other fingers up",
}


@dataclass
class PoseMatch:
    name: str
    confidence: float
    source: str = "builtin"      # "builtin" | "custom"

    @property
    def label(self) -> str:
        return LABELS.get(self.name, self.name.replace("_", " ").title())


def _extension_score(feat: F.HandFeatures, finger: int) -> float:
    """1.0 when the finger reads as clearly straight, 0.0 when clearly folded."""
    if finger == 0:
        thumb_out = -float(feat.canon[F.THUMB_TIP][0])
        return float(np.clip((thumb_out - 0.40) / 0.35, 0.0, 1.0))
    curl = float(feat.curls[finger])
    span = F.CURLED_CURL - F.EXTENDED_CURL
    return float(np.clip(1.0 - (curl - F.EXTENDED_CURL) / span, 0.0, 1.0))


def rule_scores(feat: F.HandFeatures) -> dict[str, float]:
    """Score every built-in finger-pattern rule from 0..1."""
    ext = np.array([_extension_score(feat, i) for i in range(5)])
    out: dict[str, float] = {}
    for rule in BUILTIN_RULES:
        parts = [
            ext[i] if want == E else 1.0 - ext[i]
            for i, want in enumerate(rule.pattern) if want is not X
        ]
        out[rule.name] = float(np.mean(parts)) + rule.priority if parts else 0.0
    return out


def index_pointing(feat: F.HandFeatures) -> bool:
    """Index out, the rest folded: the thumb then rests on the middle finger.

    A deliberate thumb-to-middle pinch keeps the ring finger and pinky open.
    """
    _, index, middle, ring, pinky = feat.curls
    return bool(index < 0.40 and middle - index > 0.20 and (ring + pinky) / 2 > 0.45)


def two_fingers_up(feat: F.HandFeatures) -> bool:
    """Index and middle out, ring and pinky folded, thumb anywhere."""
    _, index, middle, ring, pinky = feat.curls
    folded = (ring + pinky) / 2
    return bool(index < 0.35 and middle < 0.35 and folded > 0.38
                and folded - max(index, middle) > 0.25)


def two_fingers_still_up(feat: F.HandFeatures) -> bool:
    """Looser test for a hand already showing two fingers.

    Pointed at the camera the fingers foreshorten and hide the others,
    so the measured curls wander well past the limits for starting. They wander
    together: a middle finger far more bent than the index has gone down, and with all four
    bent alike it is an open hand seen side-on.
    """
    _, index, middle, ring, pinky = feat.curls
    folded = (ring + pinky) / 2
    return bool(index < 0.55 and middle < 0.55 and middle - index < 0.30
                and folded > 0.35 and folded - max(index, middle) > 0.15)


def two_finger_rise(feat: F.HandFeatures) -> float:
    """Where index and middle point together: +1 straight up, -1 straight down.

    Runs from the knuckles to the tips in square units (the frame is 4:3).
    Zero is level, or aimed at the camera.
    """
    raw = feat.raw
    v = (raw[F.INDEX_TIP] + raw[F.MIDDLE_TIP]
         - raw[F.INDEX_MCP] - raw[F.MIDDLE_MCP]) * np.array([1.0, 0.75, 1.0])
    n = float(np.linalg.norm(v))
    return -float(v[1]) / n if n > 1e-6 else 0.0


def two_fingers_down(feat: F.HandFeatures, already: bool = False,
                     flipping: bool = False) -> bool:
    """Index and middle pointed at the floor.

    The hand then hides its own ring finger, pinky and thumb. Recorded frames
    show them guessed as straight and touching the thumb, so the shape reads as
    "four" or a pinch. Only the two visible fingers can be trusted, and no
    other gesture points them down.

    ``flipping`` is for a hand that was scrolling a moment ago. From across the
    room the flipped fingers read as half bent, but still hang lower than those
    of a fist, which recorded frames put at -0.41 to -0.62.
    """
    if flipping and max(feat.curls[1], feat.curls[2]) < 0.80 and two_finger_rise(feat) < -0.66:
        return True
    curl, drop = (0.45, 0.45) if already else (0.30, 0.70)
    return bool(max(feat.curls[1], feat.curls[2]) < curl and two_finger_rise(feat) < -drop)


def finger_spread(feat: F.HandFeatures) -> float:
    """Gap between the index and middle fingertips, in palm lengths."""
    gap = feat.raw[F.INDEX_TIP][:2] - feat.raw[F.MIDDLE_TIP][:2]
    return float(np.linalg.norm(gap)) / max(float(feat.scale), 1e-6)


def pinch_eligible(feat: F.HandFeatures, finger: int) -> bool:
    # A curved index can touch the thumb with the other fingers still extended.
    if finger == 1 and any(feat.extended[2:]):
        return True
    # Reaching the thumb bends the index well past "extended", especially with
    # the other fingers folded. A fist folds it further still (curl near 1).
    if finger == 1:
        return bool(feat.curls[finger] < 0.80)
    return bool(feat.curls[finger] < 0.55)


def is_pinching(feat: F.HandFeatures, finger: int = 1, threshold: float = 0.26) -> bool:
    if not (1 <= finger <= 4):
        raise ValueError("finger must be 1..4")
    return bool(feat.pinch[finger - 1] < threshold and pinch_eligible(feat, finger))


def classify(
    feat: F.HandFeatures,
    pinch_threshold: float = 0.26,
    min_confidence: float = 0.55,
) -> PoseMatch:
    """Best built-in shape for this hand, or ``none`` when nothing fits."""
    if is_pinching(feat, 1, pinch_threshold):
        others = np.mean([_extension_score(feat, i) for i in (2, 3, 4)])
        if others > 0.6:
            return PoseMatch("ok", float(0.6 + 0.4 * others))
        tightness = float(np.clip(1.0 - feat.pinch[0] / max(pinch_threshold, 1e-6), 0.0, 1.0))
        return PoseMatch("pinch", float(0.65 + 0.35 * tightness))

    scores = rule_scores(feat)
    name, score = max(scores.items(), key=lambda kv: kv[1])
    score = min(score, 1.0)
    if score < min_confidence:
        return PoseMatch("none", score)

    if name == "thumb_out":
        # Distinguish up from down by where the thumb points on screen.
        thumb_dir = feat.raw[F.THUMB_TIP] - feat.raw[F.THUMB_MCP]
        name = "thumbs_up" if thumb_dir[1] < 0 else "thumbs_down"
    return PoseMatch(name, score)
