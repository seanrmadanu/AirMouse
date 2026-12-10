"""Paths, persisted settings, and the on-disk layout for user data."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent


def _home() -> Path:
    override = os.environ.get("AIRMOUSE_HOME")
    return Path(override).expanduser() if override else Path.home() / ".airmouse"


HOME = _home()
CONFIG_PATH = HOME / "config.json"
POSES_PATH = HOME / "poses.json"
BINDINGS_PATH = HOME / "bindings.json"
MODELS_DIR = HOME / "models"
MODEL_NAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

#: Bumped whenever a shipped default changes in a way that must reach existing
#: installs. A saved config overrides code defaults key by key, so without this
#: a tuning fix is silently cancelled by whatever the user already has on disk -
#: the fix ships, and nothing changes for exactly the people who needed it.
SETTINGS_VERSION = 5

#: Per-version keys to drop when upgrading, so the new default takes effect.
STALE_ON_UPGRADE: dict[int, dict[str, tuple[str, ...]]] = {
    3: {"pointer": ("anchor",)},
    2: {"gestures": ("pinch_on", "pinch_off", "click_max_ms", "drag_move_px")},
}


def migrate(raw: dict, from_version: int) -> dict:
    """Drop saved values that a newer version has deliberately re-tuned."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in raw.items()}
    dropped: list[str] = []
    for version in range(from_version + 1, SETTINGS_VERSION + 1):
        for group, keys in STALE_ON_UPGRADE.get(version, {}).items():
            section = out.get(group)
            if not isinstance(section, dict):
                continue
            for key in keys:
                if key in section:
                    del section[key]
                    dropped.append(f"{group}.{key}")
    gestures = out.get("gestures", {})
    if from_version < 4 and (gestures.get("pinch_on"), gestures.get("pinch_off")) == (0.18, 0.30):
        gestures.update(pinch_on=0.26, pinch_off=0.38)
        dropped.extend(["gestures.pinch_on", "gestures.pinch_off"])
    if from_version < 5 and gestures.get("click_max_ms") == 1200:
        gestures["click_max_ms"] = 0
        dropped.append("gestures.click_max_ms")
    out["_migrated"] = dropped
    return out


def ensure_home() -> Path:
    HOME.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return HOME


def model_path() -> Path:
    """Return the landmarker model, seeding it from the repo copy if present."""
    ensure_home()
    dest = MODELS_DIR / MODEL_NAME
    if dest.exists():
        return dest
    bundled = PROJECT_ROOT / "models" / MODEL_NAME
    if bundled.exists():
        shutil.copy2(bundled, dest)
        return dest
    return dest  # caller checks .exists() and downloads


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

@dataclass
class CameraSettings:
    index: int = 0
    width: int = 640
    height: int = 480
    mirror: bool = True          # selfie view; makes hand motion match cursor motion
    max_hands: int = 1
    detection_confidence: float = 0.5
    tracking_confidence: float = 0.5


@dataclass
class PointerSettings:
    mode: str = "absolute"       # "absolute" | "relative"
    # Active region of the frame mapped to the whole screen (normalised 0..1).
    region: list = field(default_factory=lambda: [0.22, 0.18, 0.78, 0.72])
    anchor: str = "index"         # "palm" | "index"
    # One Euro filter: lower mincutoff = smoother at rest, higher beta = snappier on fast moves.
    # One Euro filter, applied in screen pixels (tuned by sweep, see docs).
    smoothing_mincutoff: float = 1.0
    smoothing_beta: float = 0.03
    pointer_gain: float = 2.0
    relative_gain: float = 2.6
    precision_factor: float = 0.35   # cursor speed multiplier in precision mode
    # Velocity-adaptive deadzone: wide while aiming, ~0 while travelling.
    deadzone_px: float = 16.0
    deadzone_min_px: float = 1.0
    deadzone_slow_speed: float = 60.0
    deadzone_fast_speed: float = 400.0
    freeze_on_click_ms: int = 180    # hold cursor still around a click so it lands where aimed


@dataclass
class GestureSettings:
    pose_hold_ms: int = 120          # a pose must be stable this long to count as "held"
    # Thumb-to-fingertip distance in palm lengths. These must sit well below a
    # closed fist (~0.40) and below a merely fingers-near-each-other hand (~0.35),
    # or the pinch latches closed on a shape that is not a pinch and never
    # reopens - which silently kills every tap. Run `airmouse calibrate` to set
    # these from your own hand.
    pinch_on: float = 0.26           # close the pinch below this
    pinch_off: float = 0.38          # hysteresis: reopen above this
    pinch_zero: float = 0.0          # measured fingertip contact for the live display
    # A drag is a pinch you move during. This is only the fallback for a pinch
    # held still: generous, because pinching in the air is far slower than
    # clicking a mouse and a tight limit turns ordinary taps into drags.
    click_max_ms: int = 0  # zero disables timed dragging
    # Hand travel that turns a pinch into a drag, measured in palm lengths so it
    # is independent of how far you sit from the camera. Screen pixels are a
    # terrible unit here: the camera-to-screen mapping amplifies by ~2600x, which
    # puts any sane pixel threshold down among the landmark noise.
    drag_move_hand: float = 0.40
    double_click_ms: int = 420       # gap between two pinches to count as a double click
    scroll_gain: float = 3.2
    scroll_deadzone: float = 0.004
    scroll_invert_x: bool = False
    scroll_invert_y: bool = False
    sequence_step_ms: int = 350      # each pose in a chord must be held this long
    sequence_window_ms: int = 4000   # whole chord must complete inside this
    custom_pose_threshold: float = 0.62   # k-NN match confidence floor
    orientation_weight: float = 0.30

    def display_pinch_distance(self, distance: float) -> float:
        return max(0.0, distance - self.pinch_zero)


@dataclass
class Settings:
    camera: CameraSettings = field(default_factory=CameraSettings)
    pointer: PointerSettings = field(default_factory=PointerSettings)
    gestures: GestureSettings = field(default_factory=GestureSettings)
    control_enabled: bool = False    # start paused; user arms it deliberately
    show_overlay: bool = True
    version: int = SETTINGS_VERSION

    # ---- persistence -----------------------------------------------------
    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or CONFIG_PATH
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return cls()
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Settings":
        s = cls()
        raw = migrate(raw, int(raw.get("version", 1)))
        s.migrated = raw.pop("_migrated", [])
        for f in fields(cls):
            if f.name not in raw:
                continue
            value = raw[f.name]
            current = getattr(s, f.name)
            if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
                for sub in fields(current):
                    if sub.name in value:
                        setattr(current, sub.name, value[sub.name])
            else:
                setattr(s, f.name, value)
        s.version = SETTINGS_VERSION
        return s

    def save(self, path: Path | None = None) -> None:
        path = path or CONFIG_PATH
        ensure_home()
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2))
        tmp.replace(path)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
