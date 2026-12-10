"""Button and window hit testing in macOS screen points."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import hypot, isfinite
from time import monotonic

import ApplicationServices as AX

SNAP_DISTANCE = 14.0
RELEASE_DISTANCE = 24.0
AMBIGUITY_DISTANCE = 4.0
PROBE_AGE = 0.18
Point = tuple[float, float]


@dataclass(frozen=True)
class SnapTarget:
    label: str
    bounds: tuple[float, float, float, float]
    key: str = ""

    @property
    def center(self) -> Point:
        x0, y0, x1, y1 = self.bounds
        return ((x0 + x1) / 2, (y0 + y1) / 2)

    def distance(self, point: Point) -> float:
        x, y = point
        x0, y0, x1, y1 = self.bounds
        return hypot(max(x0 - x, x - x1, 0), max(y0 - y, y - y1, 0))


class TargetSnap:
    def __init__(self, desktop: DesktopTargets | None = None):
        self.local_targets: tuple[SnapTarget, ...] = ()
        self.desktop = desktop
        self.selected: SnapTarget | None = None
        self._confirmed = 0.0

    def select(self, point: Point) -> SnapTarget | None:
        now = monotonic()
        local = self.local_targets
        desktop = self.desktop.near(point) if self.desktop else ()
        # The app's own widgets may also be exposed through macOS.
        local_bounds = {target.bounds for target in local}
        targets = (*local, *(target for target in desktop if target.bounds not in local_bounds))
        ranked = sorted((t.distance(point), i, t) for i, t in enumerate(targets))
        nearest = ranked[0] if ranked else None
        clear = nearest is not None and (
            len(ranked) == 1 or ranked[1][0] - nearest[0] >= AMBIGUITY_DISTANCE
        )
        current = self.selected
        if current in targets:
            self._confirmed = now
        if (current is not None and current.distance(point) <= RELEASE_DISTANCE
                and (current in targets or (not current.key and now - self._confirmed < PROBE_AGE))):
            # A neighboring button takes over as soon as the aim is clearly in it.
            if not (clear and nearest[0] == 0 and nearest[2] != current):
                return current
        self.selected = nearest[2] if clear and nearest[0] <= SNAP_DISTANCE else None
        if self.selected is not None:
            self._confirmed = now
        return self.selected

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
            if now - t < PROBE_AGE and hypot(point[0] - x, point[1] - y) <= SNAP_DISTANCE:
                return targets
        return ()


def _attribute(element, attribute):
    err, value = AX.AXUIElementCopyAttributeValue(element, attribute, None)
    return value if not err else None


def _button(element) -> SnapTarget | None:
    button_roles = ("AXButton", "AXCheckBox", "AXRadioButton", "AXMenuButton", "AXPopUpButton")
    for _ in range(4):
        role = _attribute(element, AX.kAXRoleAttribute)
        if role in button_roles:
            break
        if role in (None, "AXWindow", "AXApplication"):
            return None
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
    if x1 - x0 > 400 or y1 - y0 > 120:
        return None
    label = (_attribute(element, AX.kAXTitleAttribute)
             or _attribute(element, AX.kAXDescriptionAttribute) or "Button")
    return SnapTarget(str(label), bounds)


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


def _probe(point: Point, requested: float) -> tuple[float, Point, tuple[SnapTarget, ...]]:
    from objc import autorelease_pool

    targets: dict[tuple, SnapTarget] = {}
    try:
        with autorelease_pool():
            system = AX.AXUIElementCreateSystemWide()
            AX.AXUIElementSetMessagingTimeout(system, 0.02)
            x, y = point
            r = SNAP_DISTANCE
            q = r / 1.414
            offsets = ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r),
                       (q, q), (-q, q), (q, -q), (-q, -q))
            for dx, dy in offsets:
                if monotonic() - requested > 0.06:
                    break
                err, element = AX.AXUIElementCopyElementAtPosition(system, x + dx, y + dy, None)
                if not err and element is not None:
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
