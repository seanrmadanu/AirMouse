"""A tiny forward-kinematic hand used to exercise the pose logic without a camera.

It is not a simulation of the detector - it produces landmark sets with the same
geometry the detector emits, so pose rules, matching and the state machine can be
tested deterministically.
"""
from __future__ import annotations

import numpy as np

from . import features as F

# Palm-local rest skeleton (palm length ~1.0, palm in the XY plane, normal +Z).
_MCP = {
    "index": np.array([-0.30, 1.00, 0.00]),
    "middle": np.array([-0.10, 1.05, 0.00]),
    "ring": np.array([0.10, 1.02, 0.00]),
    "pinky": np.array([0.30, 0.92, 0.00]),
}
_DIR = {                       # straight-finger direction, slightly fanned out
    "index": np.array([-0.16, 0.99, 0.0]),
    "middle": np.array([-0.03, 1.00, 0.0]),
    "ring": np.array([0.10, 0.99, 0.0]),
    "pinky": np.array([0.24, 0.97, 0.0]),
}
_SEG = {                       # proximal, middle, distal segment lengths
    "index": (0.42, 0.26, 0.20),
    "middle": (0.46, 0.29, 0.21),
    "ring": (0.43, 0.27, 0.20),
    "pinky": (0.33, 0.20, 0.17),
}
_THUMB_OPEN = np.array([
    [-0.22, 0.28, 0.02], [-0.45, 0.45, 0.04], [-0.68, 0.62, 0.06], [-0.86, 0.76, 0.08],
])
_THUMB_TUCKED = np.array([
    [-0.22, 0.28, 0.02], [-0.34, 0.52, -0.06], [-0.20, 0.70, -0.14], [-0.05, 0.80, -0.18],
])


def _rot_x(v: np.ndarray, deg: float) -> np.ndarray:
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c])


def _rot_matrix(roll: float, yaw: float, pitch: float) -> np.ndarray:
    rz, ry, rx = np.radians([roll, yaw, pitch])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    return Rz @ Ry @ Rx


def hand(
    curls: tuple[float, float, float, float, float] = (0, 0, 0, 0, 0),
    pinch_with: str | None = None,
    pinch_gap: float = 0.06,
    center: tuple[float, float] = (0.5, 0.5),
    size: float = 0.28,
    roll: float = 0.0,
    yaw: float = 0.0,
    pitch: float = 0.0,
    mirror: bool = False,
) -> np.ndarray:
    """Build a (21,3) landmark array in normalised image coordinates.

    ``curls`` runs thumb..pinky, 0 = straight, 1 = fully folded.
    ``pinch_with`` snaps the thumb tip onto that fingertip.
    """
    pts = np.zeros((21, 3))
    tc = float(np.clip(curls[0], 0, 1))
    thumb = _THUMB_OPEN * (1 - tc) + _THUMB_TUCKED * tc
    pts[[F.THUMB_CMC, F.THUMB_MCP, F.THUMB_IP, F.THUMB_TIP]] = thumb

    for i, name in enumerate(("index", "middle", "ring", "pinky"), start=1):
        c = float(np.clip(curls[i], 0, 1))
        mcp, d0, (l1, l2, l3) = _MCP[name], _DIR[name] / np.linalg.norm(_DIR[name]), _SEG[name]
        d_prox = _rot_x(d0, -c * 70.0)          # knuckle flexion
        pip = mcp + d_prox * l1
        d_mid = _rot_x(d_prox, -c * 95.0)       # PIP flexion
        dip = pip + d_mid * l2
        d_dist = _rot_x(d_mid, -c * 85.0)       # DIP flexion
        tip = dip + d_dist * l3
        idx = F.FINGER_CHAINS[name]
        pts[list(idx)] = np.stack([mcp, pip, dip, tip])

    if pinch_with is not None:
        target = pts[F.FINGER_CHAINS[pinch_with][3]]
        toward = target - pts[F.THUMB_IP]
        n = np.linalg.norm(toward)
        direction = toward / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
        pts[F.THUMB_TIP] = target - direction * pinch_gap
        pts[F.THUMB_IP] = pts[F.THUMB_MCP] + (pts[F.THUMB_TIP] - pts[F.THUMB_MCP]) * 0.55

    if mirror:
        pts = pts * np.array([-1.0, 1.0, 1.0])

    pts = pts @ _rot_matrix(roll, yaw, pitch).T
    pts = pts * size
    pts[:, 0] += center[0]
    pts[:, 1] = center[1] - pts[:, 1]       # image Y grows downward
    return pts


#: Canonical example hands, keyed by the pose they should classify as.
POSES: dict[str, dict] = {
    "open_palm": dict(curls=(0.0, 0.0, 0.0, 0.0, 0.0)),
    "fist": dict(curls=(1.0, 1.0, 1.0, 1.0, 1.0)),
    "point": dict(curls=(0.9, 0.0, 1.0, 1.0, 1.0)),
    "peace": dict(curls=(0.9, 0.0, 0.0, 1.0, 1.0)),
    "three": dict(curls=(0.9, 0.0, 0.0, 0.0, 1.0)),
    "four": dict(curls=(0.95, 0.0, 0.0, 0.0, 0.0)),
    "gun": dict(curls=(0.0, 0.0, 1.0, 1.0, 1.0)),
    "horns": dict(curls=(0.95, 0.0, 1.0, 1.0, 0.0)),
    "shaka": dict(curls=(0.0, 1.0, 1.0, 1.0, 0.0)),
    "pinky_up": dict(curls=(0.95, 1.0, 1.0, 1.0, 0.0)),
    "thumbs_up": dict(curls=(0.0, 1.0, 1.0, 1.0, 1.0), roll=-95.0),
    "pinch": dict(curls=(0.0, 0.25, 1.0, 1.0, 1.0), pinch_with="index"),
    "ok": dict(curls=(0.0, 0.35, 0.0, 0.0, 0.0), pinch_with="index"),
}


def pose(name: str, **overrides) -> np.ndarray:
    kwargs = dict(POSES[name])
    kwargs.update(overrides)
    return hand(**kwargs)
