"""Storage and matching for hand poses the user records themselves."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import config
from . import features as F

MIN_SAMPLES = 12
TARGET_SAMPLES = 40
#: Fallback accept radius before a pose has enough samples to measure its own spread.
DEFAULT_RADIUS = 0.45
MIN_RADIUS, MAX_RADIUS = 0.30, 0.80


@dataclass
class RecordedPose:
    name: str
    label: str
    samples: np.ndarray                 # (N, D) descriptors
    orientation_weight: float = 0.30
    hint: str = ""
    created: float = field(default_factory=time.time)

    @property
    def centroid(self) -> np.ndarray:
        return self.samples.mean(axis=0)

    @property
    def spread(self) -> float:
        """Mean distance of the samples from their centroid."""
        if len(self.samples) < 2:
            return DEFAULT_RADIUS / 2.5
        return float(np.linalg.norm(self.samples - self.centroid, axis=1).mean())

    @property
    def radius(self) -> float:
        """How far a hand may sit from this pose and still match it.

        Derived from the pose's own sample spread, so a gesture the user held
        very steadily matches tightly and a looser one stays forgiving.
        """
        return float(np.clip(2.5 * self.spread, MIN_RADIUS, MAX_RADIUS))

    def distance(self, descriptor: np.ndarray, k: int = 5) -> float:
        """Mean distance to the ``k`` nearest recorded samples."""
        d = np.linalg.norm(self.samples - descriptor, axis=1)
        k = max(1, min(k, len(d)))
        return float(np.sort(d)[:k].mean())

    def confidence(self, descriptor: np.ndarray) -> float:
        """1.0 = dead on, 0.5 = exactly at the accept radius, 0.0 = far away."""
        return float(np.clip(1.0 - 0.5 * self.distance(descriptor) / self.radius, 0.0, 1.0))

    def to_dict(self) -> dict:
        return {
            "name": self.name, "label": self.label, "hint": self.hint,
            "orientation_weight": self.orientation_weight, "created": self.created,
            "samples": [[round(float(v), 5) for v in row] for row in self.samples],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RecordedPose":
        return cls(
            name=d["name"], label=d.get("label", d["name"]), hint=d.get("hint", ""),
            samples=np.asarray(d["samples"], dtype=np.float32),
            orientation_weight=d.get("orientation_weight", 0.30),
            created=d.get("created", time.time()),
        )


class PoseLibrary:
    """The set of user-recorded poses, persisted as JSON."""

    def __init__(self, poses: list[RecordedPose] | None = None, path: Path | None = None):
        self.path = path or config.POSES_PATH
        self.poses: dict[str, RecordedPose] = {p.name: p for p in (poses or [])}

    # ---- persistence -----------------------------------------------------
    @classmethod
    def load(cls, path: Path | None = None) -> "PoseLibrary":
        path = path or config.POSES_PATH
        lib = cls(path=path)
        if path.exists():
            try:
                raw = json.loads(path.read_text())
                for d in raw.get("poses", []):
                    p = RecordedPose.from_dict(d)
                    lib.poses[p.name] = p
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                pass
        return lib

    def save(self) -> None:
        config.ensure_home()
        payload = {"version": 1, "poses": [p.to_dict() for p in self.poses.values()]}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.path)

    # ---- editing ---------------------------------------------------------
    def add(self, pose: RecordedPose) -> None:
        self.poses[pose.name] = pose

    def remove(self, name: str) -> bool:
        return self.poses.pop(name, None) is not None

    def rename(self, name: str, label: str) -> bool:
        if name in self.poses:
            self.poses[name].label = label
            return True
        return False

    def __contains__(self, name: str) -> bool:
        return name in self.poses

    def __len__(self) -> int:
        return len(self.poses)

    def names(self) -> list[str]:
        return list(self.poses)

    # ---- matching --------------------------------------------------------
    def match(self, feat: F.HandFeatures, threshold: float = 0.62) -> tuple[str, float] | None:
        """Best custom pose for this hand, or None if nothing is close enough."""
        best: tuple[str, float] | None = None
        for pose in self.poses.values():
            conf = pose.confidence(feat.descriptor(pose.orientation_weight))
            if conf >= threshold and (best is None or conf > best[1]):
                best = (pose.name, conf)
        return best

    def nearest(self, feat: F.HandFeatures) -> tuple[str, float] | None:
        """Closest custom pose regardless of threshold - used by the recorder UI."""
        scored = [
            (p.name, p.confidence(feat.descriptor(p.orientation_weight)))
            for p in self.poses.values()
        ]
        return max(scored, key=lambda kv: kv[1]) if scored else None


def sample_quality(samples: np.ndarray) -> float:
    """0..1 score for how steadily a pose was held while recording."""
    if len(samples) < 2:
        return 0.0
    spread = float(np.linalg.norm(samples - samples.mean(axis=0), axis=1).mean())
    return float(np.clip(1.0 - spread / 0.55, 0.0, 1.0))
