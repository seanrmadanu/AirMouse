"""Display geometry and the camera-space -> screen-space mapping."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import Quartz


@dataclass(frozen=True)
class Display:
    ident: int
    x: float
    y: float
    width: float
    height: float
    is_main: bool

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)


def displays() -> list[Display]:
    err, ids, count = Quartz.CGGetActiveDisplayList(16, None, None)
    if err:
        raise RuntimeError(f"CGGetActiveDisplayList failed: {err}")
    main = Quartz.CGMainDisplayID()
    out = []
    for d in list(ids)[:count]:
        b = Quartz.CGDisplayBounds(d)
        out.append(Display(int(d), float(b.origin.x), float(b.origin.y),
                           float(b.size.width), float(b.size.height), d == main))
    return out


def desktop_bounds(main_only: bool = True) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of the target area, in global screen points."""
    ds = displays()
    if not ds:
        return (0.0, 0.0, 1440.0, 900.0)
    if main_only:
        d = next((x for x in ds if x.is_main), ds[0])
        return d.bounds
    x0 = min(d.x for d in ds); y0 = min(d.y for d in ds)
    x1 = max(d.x + d.width for d in ds); y1 = max(d.y + d.height for d in ds)
    return (x0, y0, x1, y1)


class ScreenMapper:
    """Maps the active rectangle of the camera frame onto the screen.

    The active region is deliberately smaller than the full frame so the whole
    screen is reachable without moving your hand out of view.
    """

    def __init__(self, region: list[float] | tuple[float, ...], main_only: bool = True):
        self.region = list(region)
        self.main_only = main_only
        self.refresh()

    def refresh(self) -> None:
        self.bounds = desktop_bounds(self.main_only)

    @property
    def size(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bounds
        return (x1 - x0, y1 - y0)

    def to_screen(self, nx: float, ny: float, clip: bool = True) -> np.ndarray:
        """Normalised camera point (0..1) -> global screen point.

        With ``clip=False`` a hand beyond the region maps past the screen edge,
        which lets the pointer keep travelling until it reaches the edge.
        """
        rx0, ry0, rx1, ry1 = self.region
        u = (nx - rx0) / max(rx1 - rx0, 1e-6)
        v = (ny - ry0) / max(ry1 - ry0, 1e-6)
        if clip:
            u = float(np.clip(u, 0.0, 1.0))
            v = float(np.clip(v, 0.0, 1.0))
        x0, y0, x1, y1 = self.bounds
        return np.array([x0 + u * (x1 - x0), y0 + v * (y1 - y0)])

    def resize(self, width: float, height: float, about: np.ndarray) -> None:
        """Change the region's size; ``about`` keeps mapping to the same screen point."""
        x0, y0, x1, y1 = self.region
        u = (about[0] - x0) / max(x1 - x0, 1e-6)
        v = (about[1] - y0) / max(y1 - y0, 1e-6)
        left, top = about[0] - u * width, about[1] - v * height
        self.region = [left, top, left + width, top + height]

    def shift(self, by: np.ndarray) -> np.ndarray:
        """Slide the region so everything maps ``by`` screen points further on."""
        x0, y0, x1, y1 = self.region
        w, h = self.size
        dx, dy = -by[0] / w * (x1 - x0), -by[1] / h * (y1 - y0)
        self.region = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
        return by

    def clamp(self, point: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self.bounds
        return np.array([
            float(np.clip(point[0], x0, x1 - 1)),
            float(np.clip(point[1], y0, y1 - 1)),
        ])
