"""Matching ordered runs of poses - the gesture equivalent of a keyboard chord."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SequenceSpec:
    ident: str
    poses: tuple[str, ...]
    label: str = ""

    def __post_init__(self) -> None:
        self.poses = tuple(self.poses)
        if len(self.poses) < 2:
            raise ValueError("a gesture sequence needs at least two poses")


@dataclass
class _Entry:
    pose: str
    start: float


class SequenceMatcher:
    """Watches stable-pose entries and reports completed sequences.

    Transitional shapes are filtered out rather than breaking the run: moving
    from a fist to a peace sign drags the hand through shapes the classifier
    cannot name, and a user should not have to avoid that to type a chord.
    """

    def __init__(self, step_s: float = 0.35, window_s: float = 4.0, max_history: int = 12):
        self.step_s = step_s
        self.window_s = window_s
        self.max_history = max_history
        self._history: list[_Entry] = []
        self._fired: dict[str, int] = {}     # sequence id -> history revision it fired at
        self._revision = 0

    def reset(self) -> None:
        self._history.clear()
        self._fired.clear()
        self._revision = 0

    def on_pose_enter(self, pose: str, t: float) -> None:
        if pose == "none":
            return
        self._history.append(_Entry(pose, t))
        self._revision += 1
        if len(self._history) > self.max_history:
            del self._history[: len(self._history) - self.max_history]

    def _held(self, index: int, now: float) -> float:
        """How long the pose at ``index`` was held."""
        if index + 1 < len(self._history):
            return self._history[index + 1].start - self._history[index].start
        return now - self._history[index].start

    def update(self, specs: list[SequenceSpec], now: float) -> list[str]:
        """Sequence ids completed as of ``now``. Each fires once per performance."""
        fired: list[str] = []
        for spec in specs:
            n = len(spec.poses)
            if len(self._history) < n:
                continue
            tail = self._history[-n:]
            if tuple(e.pose for e in tail) != spec.poses:
                continue
            base = len(self._history) - n
            if any(self._held(base + i, now) < self.step_s for i in range(n)):
                continue
            if (now - tail[0].start) > self.window_s:
                continue
            if self._fired.get(spec.ident) == self._revision:
                continue
            self._fired[spec.ident] = self._revision
            fired.append(spec.ident)
        return fired

    @property
    def recent(self) -> list[str]:
        return [e.pose for e in self._history]


class SequenceRecorder:
    """Collects the poses a user performs while defining a new chord."""

    def __init__(self, step_s: float = 0.35, max_len: int = 6):
        self.step_s = step_s
        self.max_len = max_len
        self.poses: list[str] = []
        self._pending: str | None = None
        self._since: float = 0.0

    def reset(self) -> None:
        self.poses.clear()
        self._pending = None

    def update(self, stable_pose: str, t: float) -> bool:
        """Feed the current stable pose. True when a new step was accepted."""
        if stable_pose == "none":
            self._pending = None
            return False
        if stable_pose != self._pending:
            self._pending = stable_pose
            self._since = t
            return False
        if (t - self._since) < self.step_s:
            return False
        if self.poses and self.poses[-1] == stable_pose:
            return False
        if len(self.poses) >= self.max_len:
            return False
        self.poses.append(stable_pose)
        return True


def prefix_conflicts(specs: list[SequenceSpec]) -> list[tuple[str, str]]:
    """Pairs (shorter, longer) where one sequence is a prefix of another.

    Such a pair is genuinely ambiguous in time: the shorter chord completes and
    fires before the user has finished performing the longer one. Rejecting the
    pair when it is created is far kinder than silently firing both, or than
    delaying every short chord to wait and see.
    """
    out: list[tuple[str, str]] = []
    for a in specs:
        for b in specs:
            if a.ident == b.ident or len(a.poses) >= len(b.poses):
                continue
            if b.poses[: len(a.poses)] == a.poses:
                out.append((a.ident, b.ident))
    return out


def conflicts_with(candidate: tuple[str, ...], existing: list[SequenceSpec]) -> str | None:
    """Return the id of an existing sequence that clashes with ``candidate``."""
    cand = tuple(candidate)
    for spec in existing:
        if spec.poses == cand:
            return spec.ident
        n = min(len(cand), len(spec.poses))
        if cand[:n] == spec.poses[:n]:
            return spec.ident
    return None
