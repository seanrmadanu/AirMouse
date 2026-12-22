"""Button and window hit testing in macOS screen points."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import hypot, isfinite
from time import monotonic

import hashlib
import json
from pathlib import Path

import ApplicationServices as AX

#: How close the aim must come to a control's edge before the cursor jumps to
#: its center, in screen points. Generous, because a hand cannot hold a 20pt
#: toolbar button the way a mouse can.
SNAP_DISTANCE = 30.0
#: Once snapped, the cursor stays on the control until the aim leaves it by this much.
RELEASE_DISTANCE = 36.0
#: The nearest control must be this much closer than the next one to snap.
AMBIGUITY_DISTANCE = 6.0
#: Once past a snapped button's edge, the aim moves to a neighbor as soon as it
#: is this much closer to the neighbor.
HOP_MARGIN = 2.0
#: Like a phone keyboard growing the likely next key: the choice between nearby
#: controls uses where the hand is heading (this far ahead, in seconds) and how
#: often each control has been clicked, worth up to this many points.
LOOK_AHEAD_S = 0.10
FAMILIAR_BONUS = 10.0
#: Faster than this the hand is travelling past controls, not choosing one.
TRAVEL_SPEED = 1100.0
#: Close, minimize and zoom only attract the cursor from this near. They sit
#: beside everything and a stray click on them loses the window.
CAREFUL_DISTANCE = 3.0
CAREFUL_SUBROLES = ("AXCloseButton", "AXMinimizeButton", "AXZoomButton", "AXFullScreenButton")
PROBE_AGE = 0.25

#: Roles that are clickable in their own right.
CLICKABLE_ROLES = (
    "AXButton", "AXCheckBox", "AXRadioButton", "AXMenuButton", "AXPopUpButton",
    "AXLink", "AXMenuBarItem", "AXMenuItem", "AXDockItem", "AXTab",
    "AXDisclosureTriangle", "AXComboBox", "AXIncrementor", "AXColorWell",
    "AXSegmentedControl", "AXTextField", "AXSearchField",
)
#: Roles never treated as one control, however they answer AXPress.
CONTAINER_ROLES = (None, "AXWindow", "AXApplication", "AXScrollArea", "AXWebArea",
                   "AXSplitGroup", "AXTable", "AXOutline", "AXList", "AXBrowser")
Point = tuple[float, float]


@dataclass(frozen=True)
class SnapTarget:
    label: str
    bounds: tuple[float, float, float, float]
    key: str = ""
    careful: bool = False       # needs deliberate aim: close, minimize, zoom

    @property
    def center(self) -> Point:
        x0, y0, x1, y1 = self.bounds
        return ((x0 + x1) / 2, (y0 + y1) / 2)

    def distance(self, point: Point) -> float:
        x, y = point
        x0, y0, x1, y1 = self.bounds
        return hypot(max(x0 - x, x - x1, 0), max(y0 - y, y - y1, 0))


class ClickHabits:
    """Which controls get clicked, so frequent ones win a close call.

    Only a short hash of each control's name and size is kept, never the name.
    """

    LIMIT = 300

    def __init__(self, path: Path | None = None):
        self.path = path
        self._counts: dict[str, float] = {}
        if path is not None:
            try:
                saved = json.loads(path.read_text())
                self._counts = {str(k): float(v) for k, v in saved.items()}
            except (OSError, ValueError, AttributeError, TypeError):
                pass

    @staticmethod
    def _key(target: SnapTarget) -> str:
        x0, y0, x1, y1 = target.bounds
        text = f"{target.key}|{target.label}|{round((x1 - x0) / 4)}x{round((y1 - y0) / 4)}"
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def add(self, target: SnapTarget) -> None:
        # Older clicks fade, so habits follow what the user does now.
        self._counts = {k: v * 0.99 for k, v in self._counts.items()}
        key = self._key(target)
        self._counts[key] = self._counts.get(key, 0.0) + 1.0
        if len(self._counts) > self.LIMIT:
            del self._counts[min(self._counts, key=self._counts.get)]

    def bonus(self, target: SnapTarget) -> float:
        n = self._counts.get(self._key(target), 0.0)
        return FAMILIAR_BONUS * n / (n + 4.0)

    def save(self) -> None:
        if self.path is None or not self._counts:
            return
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._counts))
            tmp.replace(self.path)
        except OSError:
            pass


def _innermost(targets: list[SnapTarget], point: Point) -> list[SnapTarget]:
    """Drop a control that wraps another one the aim is on, such as a row's button."""
    def wraps(a: SnapTarget, b: SnapTarget) -> bool:
        return (a != b and a.bounds != b.bounds
                and a.bounds[0] <= b.bounds[0] and a.bounds[1] <= b.bounds[1]
                and a.bounds[2] >= b.bounds[2] and a.bounds[3] >= b.bounds[3])
    return [t for t in targets
            if not any(wraps(t, u) and u.distance(point) <= AMBIGUITY_DISTANCE for u in targets)]


class TargetSnap:
    def __init__(self, desktop: DesktopTargets | None = None):
        self.local_targets: tuple[SnapTarget, ...] = ()
        self.desktop = desktop
        self.own_window = False         # only snap to the app's own controls
        self.selected: SnapTarget | None = None
        self._confirmed = 0.0
        self.habits = ClickHabits()

    def learn(self) -> None:
        """The user just clicked; remember what on."""
        if self.selected is not None:
            self.habits.add(self.selected)

    def select(self, point: Point, velocity: Point = (0.0, 0.0)) -> SnapTarget | None:
        """The control the user means, or None. ``velocity`` is in points/s."""
        now = monotonic()
        ahead = (point[0] + velocity[0] * LOOK_AHEAD_S, point[1] + velocity[1] * LOOK_AHEAD_S)
        local = self.local_targets
        desktop = self.desktop.near(point) if self.desktop and not self.own_window else ()
        # The app's own widgets may also be exposed through macOS.
        local_bounds = {target.bounds for target in local}
        targets = _innermost(
            [*local, *(target for target in desktop if target.bounds not in local_bounds)], point)
        current = self.selected
        if current in targets:
            self._confirmed = now
        if hypot(*velocity) > TRAVEL_SPEED:
            self.selected = None
            return None

        def cost(target: SnapTarget) -> float:
            """Distance to the aim, now and where it is heading. Lower is likelier."""
            return 0.6 * target.distance(point) + 0.4 * target.distance(ahead)

        def reachable(target: SnapTarget) -> bool:
            limit = CAREFUL_DISTANCE if target.careful else SNAP_DISTANCE
            return target.distance(point) <= limit

        ranked = sorted((cost(t) - self.habits.bonus(t), i, t)
                        for i, t in enumerate(targets) if reachable(t))
        # An aim resting on a control means that control, however close the next.
        inside = [t for t in targets if t.distance(point) == 0]
        if len(inside) == 1 and inside[0].distance(ahead) <= AMBIGUITY_DISTANCE:
            pick = inside[0]
        elif ranked and (len(ranked) == 1 or ranked[1][0] - ranked[0][0] >= AMBIGUITY_DISTANCE):
            pick = ranked[0][2]
        else:
            pick = None

        known = current in targets or (
            current is not None and not current.key and now - self._confirmed < PROBE_AGE)
        if current is not None and known and cost(current) <= RELEASE_DISTANCE:
            # A neighboring button takes over as soon as the aim is clearly
            # closer to it, so hopping along a toolbar takes little travel.
            others = [r for r in ranked if r[2] != current]
            rival = others[0][2] if others and (
                len(others) == 1 or others[1][0] - others[0][0] >= AMBIGUITY_DISTANCE) else None
            if pick is not None and pick != current:
                rival = pick
            if rival is None or cost(rival) + HOP_MARGIN > cost(current):
                return current
            pick = rival
        self.selected = pick
        if pick is not None:
            self._confirmed = now
        return pick

    def clear(self) -> None:
        self.selected = None


class DesktopTargets:
    """Probe nearby accessible buttons off the frame-processing thread."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="airmouse-buttons")
        self._pending: Future | None = None
        self._sample: tuple[float, Point, tuple[SnapTarget, ...]] | None = None
        self._requested = 0.0

    def title_bar(self, point: Point) -> Future[bool]:
        return self._executor.submit(_hit_title_bar, point)

    def near(self, point: Point) -> tuple[SnapTarget, ...]:
        now = monotonic()
        if self._pending is not None and self._pending.done():
            self._sample = self._pending.result()
            self._pending = None
        if self._pending is None and now - self._requested >= 0.035:
            self._pending = self._executor.submit(_probe, point, now)
            self._requested = now
        if self._sample is not None:
            t, (x, y), targets = self._sample
            if now - t < PROBE_AGE and hypot(point[0] - x, point[1] - y) <= 2 * SNAP_DISTANCE:
                return targets
        return ()


def _attribute(element, attribute):
    err, value = AX.AXUIElementCopyAttributeValue(element, attribute, None)
    return value if not err else None


def _pressable(element) -> bool:
    err, actions = AX.AXUIElementCopyActionNames(element, None)
    return not err and actions is not None and "AXPress" in actions


def _button(element) -> SnapTarget | None:
    """The clickable control at or just above ``element``, if there is one."""
    for _ in range(5):
        role = _attribute(element, AX.kAXRoleAttribute)
        if role in CLICKABLE_ROLES:
            break
        if role in CONTAINER_ROLES:
            return None
        # Web pages and custom views expose many clickable things as plain
        # groups, images or cells that answer AXPress.
        if role in ("AXGroup", "AXImage", "AXCell", "AXStaticText", "AXRow") and _pressable(element):
            break
        element = _attribute(element, AX.kAXParentAttribute)
        if element is None:
            return None
    else:
        return None
    if _attribute(element, AX.kAXEnabledAttribute) is False:
        return None
    bounds = _bounds(element)
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    if x1 - x0 > 420 or y1 - y0 > 120 or x1 - x0 < 4 or y1 - y0 < 4:
        return None
    label = (_attribute(element, AX.kAXTitleAttribute)
             or _attribute(element, AX.kAXDescriptionAttribute) or "Button")
    return SnapTarget(str(label), bounds,
                      careful=_attribute(element, AX.kAXSubroleAttribute) in CAREFUL_SUBROLES)


def _bounds(element) -> tuple[float, float, float, float] | None:
    position = _attribute(element, AX.kAXPositionAttribute)
    size = _attribute(element, AX.kAXSizeAttribute)
    if position is None or size is None:
        return None
    have_position, origin = AX.AXValueGetValue(position, AX.kAXValueCGPointType, None)
    have_size, extent = AX.AXValueGetValue(size, AX.kAXValueCGSizeType, None)
    if not have_position or not have_size:
        return None
    x, y, w, h = origin.x, origin.y, extent.width, extent.height
    if not (all(map(isfinite, (x, y, w, h))) and w > 0 and h > 0):
        return None
    return (x, y, x + w, y + h)


def title_bar_contains(point: Point, bounds: tuple[float, float, float, float]) -> bool:
    """Conservative fallback for windows that expose their chrome as AXWindow."""
    x, y = point
    x0, y0, x1, y1 = bounds
    # Leave out traffic lights, resize edges, and the toolbar/content region.
    return x0 + 65 <= x < x1 - 8 and y0 + 4 <= y < min(y0 + 28, y1)


def _hit_title_bar(point: Point) -> bool:
    from objc import autorelease_pool

    try:
        with autorelease_pool():
            system = AX.AXUIElementCreateSystemWide()
            AX.AXUIElementSetMessagingTimeout(system, 0.02)
            err, hit = AX.AXUIElementCopyElementAtPosition(system, *point, None)
            if err or hit is None:
                return False
            role = _attribute(hit, AX.kAXRoleAttribute)
            if role not in ("AXWindow", "AXTitleBar", "AXStaticText"):
                return False
            window = hit if role == "AXWindow" else _attribute(hit, AX.kAXWindowAttribute)
            if window is None or _attribute(window, "AXFullScreen"):
                return False
            bounds = _bounds(window)
            if bounds is None or not title_bar_contains(point, bounds):
                return False
            if role == "AXStaticText":
                return hit == _attribute(window, AX.kAXTitleUIElementAttribute)
            return True
    except (TypeError, ValueError, RuntimeError, AttributeError):
        return False


def _ring(radius: float, count: int = 8) -> list[Point]:
    from math import cos, pi, sin
    return [(radius * cos(2 * pi * i / count), radius * sin(2 * pi * i / count))
            for i in range(count)]


#: Sample points around the aim: the center, then two rings out to the snap distance.
PROBE_OFFSETS: tuple[Point, ...] = ((0.0, 0.0), *_ring(SNAP_DISTANCE * 0.45),
                                    *_ring(SNAP_DISTANCE, 12))

#: Chromium and Electron apps build their accessibility tree only for assistive
#: technology that asks. Without this, links and buttons inside Chrome, Slack,
#: VS Code and similar apps are invisible to snapping.
_ENABLED_PIDS: set[int] = set()


def _enable_app_accessibility(element) -> None:
    err, pid = AX.AXUIElementGetPid(element, None)
    if err or not pid or pid in _ENABLED_PIDS:
        return
    _ENABLED_PIDS.add(pid)
    try:
        app = AX.AXUIElementCreateApplication(pid)
        AX.AXUIElementSetAttributeValue(app, "AXManualAccessibility", True)
    except (TypeError, ValueError, RuntimeError, AttributeError):
        pass


def _probe(point: Point, requested: float) -> tuple[float, Point, tuple[SnapTarget, ...]]:
    from objc import autorelease_pool

    targets: dict[tuple, SnapTarget] = {}
    try:
        with autorelease_pool():
            system = AX.AXUIElementCreateSystemWide()
            AX.AXUIElementSetMessagingTimeout(system, 0.02)
            x, y = point
            for dx, dy in PROBE_OFFSETS:
                if monotonic() - requested > 0.08:
                    break
                err, element = AX.AXUIElementCopyElementAtPosition(system, x + dx, y + dy, None)
                if not err and element is not None:
                    _enable_app_accessibility(element)
                    target = _button(element)
                    if target is not None and target.bounds not in targets:
                        # Verify the click point is still exposed, for partially covered windows.
                        cx, cy = target.center
                        err, center = AX.AXUIElementCopyElementAtPosition(system, cx, cy, None)
                        if not err and center is not None and _button(center) == target:
                            targets[target.bounds] = target
    except (TypeError, ValueError, RuntimeError, AttributeError):
        pass  # Some apps expose incomplete or invalid accessibility geometry.
    return requested, point, tuple(targets.values())
