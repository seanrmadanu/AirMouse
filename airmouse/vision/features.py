"""Turn 21 raw hand landmarks into a stable, comparable description of a hand.

Everything downstream (pose rules, custom-pose matching, the pointer) reads
`HandFeatures` rather than raw landmarks, so the rest of the app never has to
care about camera distance, hand size, or which way the hand is rotated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- landmark indices (MediaPipe hand model) ------------------------------
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
FINGER_CHAINS = {
    "thumb": (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}
TIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
MCPS = (THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

# Connections used for drawing the skeleton overlay.
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

EXTENDED_CURL = 0.32     # below this a finger counts as straight
CURLED_CURL = 0.55       # above this it counts as folded


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros_like(v)


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at ``b`` in degrees; 180 means the joint is straight."""
    v1, v2 = _unit(a - b), _unit(c - b)
    d = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return float(np.degrees(np.arccos(d)))


def palm_basis(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (origin, 3x3 rotation whose columns are across/up/normal, scale)."""
    origin = pts[WRIST]
    mid_knuckle = (pts[INDEX_MCP] + pts[RING_MCP]) * 0.5
    up = _unit(mid_knuckle - origin)
    across = _unit(pts[PINKY_MCP] - pts[INDEX_MCP])
    normal = _unit(np.cross(across, up))
    # Re-orthogonalise so the basis is exactly orthonormal even for noisy input.
    across = _unit(np.cross(up, normal))
    scale = float(np.linalg.norm(mid_knuckle - origin))
    if scale < 1e-6:
        scale = 1e-6
    return origin, np.stack([across, up, normal], axis=1), scale


def canonical(pts: np.ndarray, left_handed: bool = False) -> np.ndarray:
    """Landmarks in the hand's own frame: origin at wrist, palm length 1.

    Mirror-image hands are folded onto each other by flipping the palm normal,
    so a pose recorded with one hand still matches when shown with the other.
    """
    origin, rot, scale = palm_basis(pts)
    local = (pts - origin) @ rot / scale
    if left_handed:
        local = local * np.array([1.0, 1.0, -1.0])
    return local


@dataclass
class HandFeatures:
    """A single hand, described in a camera-independent way."""
    raw: np.ndarray            # (21,3) normalised image coords, as delivered
    canon: np.ndarray          # (21,3) hand-local frame, palm length 1
    curls: np.ndarray          # (5,) 0 = straight, 1 = fully folded
    extended: np.ndarray       # (5,) bool
    spreads: np.ndarray        # (4,) normalised gaps between adjacent fingertips
    pinch: np.ndarray          # (4,) thumb-tip distance to each other fingertip
    palm_center: np.ndarray    # (3,) image coords, stable under finger movement
    index_tip: np.ndarray      # (3,) image coords
    palm_normal: np.ndarray    # (3,) unit vector in image space
    up_vector: np.ndarray      # (3,) wrist->knuckles, unit, image space
    roll_deg: float            # in-plane rotation of the hand, degrees
    scale: float               # palm length in normalised image units (depth proxy)
    handedness: str            # "Left" | "Right" | "Unknown"
    score: float               # detector confidence

    @property
    def extended_count(self) -> int:
        return int(self.extended.sum())

    def finger(self, name: str) -> bool:
        return bool(self.extended[FINGER_NAMES.index(name)])

    def descriptor(self, orientation_weight: float = 0.30) -> np.ndarray:
        """Flat vector used to compare this hand against recorded poses.

        A left hand is the mirror image of a right one, so its orientation
        vectors come out reflected in x. Undoing that reflection here lets a
        pose recorded with one hand match when shown with the other, while
        leaving the vertical component - which is what separates thumbs-up
        from thumbs-down - untouched.
        """
        shape = self.canon[1:].reshape(-1)          # 60 dims, wrist is the origin
        flip = -1.0 if self.handedness == "Left" else 1.0
        orient = np.array([
            self.palm_normal[0] * flip, self.palm_normal[1], self.palm_normal[2],
            self.up_vector[0] * flip, self.up_vector[1], self.up_vector[2],
        ]) * orientation_weight
        return np.concatenate([shape, orient]).astype(np.float32)


def _curl(pts: np.ndarray, chain: tuple[int, int, int, int]) -> float:
    a, b, c, d = chain
    straightness = joint_angle(pts[a], pts[b], pts[c]) + joint_angle(pts[b], pts[c], pts[d])
    return float(np.clip((360.0 - straightness) / 180.0, 0.0, 1.0))


def extract(landmarks: np.ndarray, handedness: str = "Unknown", score: float = 1.0) -> HandFeatures:
    """Build `HandFeatures` from a (21,3) array of normalised image landmarks."""
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.shape != (21, 3):
        raise ValueError(f"expected (21,3) landmarks, got {pts.shape}")

    left = handedness == "Left"
    canon = canonical(pts, left_handed=left)
    _, rot, scale = palm_basis(pts)

    curls = np.array([_curl(pts, FINGER_CHAINS[n]) for n in FINGER_NAMES])

    # The thumb barely bends when it tucks into a fist, so judge it by where the
    # tip sits relative to the palm instead of by joint angles alone.
    thumb_out = -float(canon[THUMB_TIP][0])
    extended = (curls < EXTENDED_CURL).copy()
    extended[0] = bool(thumb_out > 0.62 and curls[0] < 0.62)

    tips_c = canon[list(TIPS)]
    spreads = np.array([float(np.linalg.norm(tips_c[i + 1] - tips_c[i])) for i in range(4)])
    pinch = np.array([float(np.linalg.norm(tips_c[0] - tips_c[i])) for i in range(1, 5)])

    palm_center = pts[list(PALM_POINTS)].mean(axis=0)
    up_vec = rot[:, 1]
    # `across` runs index->pinky, which reverses between hands, so the derived
    # normal flips sign for a left hand even when the palm faces the same way.
    # Undo that so orientation means the same thing for both hands.
    normal = rot[:, 2] * (-1.0 if left else 1.0)
    roll = float(np.degrees(np.arctan2(up_vec[0], -up_vec[1])))

    return HandFeatures(
        raw=pts, canon=canon, curls=curls, extended=extended, spreads=spreads,
        pinch=pinch, palm_center=palm_center, index_tip=pts[INDEX_TIP],
        palm_normal=normal, up_vector=up_vec, roll_deg=roll, scale=scale,
        handedness=handedness, score=score,
    )


#: Pointer anchors. The index fingertip moves whenever the finger bends to
#: pinch, so pointing with it drags the cursor off the button you meant to
#: click. The index knuckle stays put while the finger and thumb close.
ANCHORS = ("finger", "index", "knuckle", "palm")

#: Finger aiming adds the finger's tilt, amplified, to the fingertip position,
#: so tilting the finger alone crosses the screen while the palm stays put.
FINGER_GAIN = 1.5
#: Finger direction (palm lengths, image axes) that adds nothing: between
#: pointing straight up and pointing at the screen.
FINGER_NEUTRAL = (0.0, -0.6)


def anchor_point(feat: HandFeatures, anchor: str = "knuckle") -> np.ndarray:
    """The 2D image point that steers the cursor for this anchor."""
    if anchor == "finger":
        tip, base = feat.raw[INDEX_TIP], feat.raw[INDEX_MCP]
        tilt = (tip - base)[:2] - np.array(FINGER_NEUTRAL) * feat.scale
        p = tip[:2] + FINGER_GAIN * tilt
    elif anchor == "index":
        p = feat.raw[INDEX_TIP]
    elif anchor == "palm":
        p = feat.palm_center
    else:
        p = feat.raw[INDEX_MCP]
    return np.array([float(p[0]), float(p[1])])

