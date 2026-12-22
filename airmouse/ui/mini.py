"""A small floating window with the live camera, for screen recordings.

Tk windows cannot float over full-screen apps or stay out of the focus order,
so this is a native non-activating panel: on every desktop, above every app,
and never the active window. It holds the video and a close button, nothing else.
"""
from __future__ import annotations

import AppKit
import cv2
import numpy as np
import objc
import Quartz

WIDTH = 256
MARGIN = 20
CLOSE = 26


class AirMouseMiniPanel(AppKit.NSPanel):
    def canBecomeKeyWindow(self):
        return False

    def canBecomeMainWindow(self):
        return False

    # Invisible to accessibility, so the cursor never snaps to it.
    def isAccessibilityElement(self):
        return False


class AirMouseVideoView(AppKit.NSView):
    def acceptsFirstMouse_(self, _event):
        return True

    def mouseDown_(self, event):
        self.window().performWindowDragWithEvent_(event)

    def isAccessibilityElement(self):
        return False


class AirMouseCloseView(AppKit.NSView):
    on_close = None

    def acceptsFirstMouse_(self, _event):
        return True

    def mouseDown_(self, _event):
        pass

    def mouseUp_(self, event):
        point = self.convertPoint_fromView_(event.locationInWindow(), None)
        if self.on_close is not None and AppKit.NSPointInRect(point, self.bounds()):
            self.on_close()

    def isAccessibilityElement(self):
        return False

    def drawRect_(self, _rect):
        b = self.bounds()
        AppKit.NSColor.colorWithWhite_alpha_(0.0, 0.65).setFill()
        AppKit.NSBezierPath.bezierPathWithOvalInRect_(AppKit.NSInsetRect(b, 2, 2)).fill()
        cross = AppKit.NSBezierPath.bezierPath()
        a, z = b.size.width * 0.35, b.size.width * 0.65
        for x0, y0, x1, y1 in ((a, a, z, z), (a, z, z, a)):
            cross.moveToPoint_((x0, y0))
            cross.lineToPoint_((x1, y1))
        cross.setLineWidth_(2.0)
        cross.setLineCapStyle_(AppKit.NSLineCapStyleRound)
        AppKit.NSColor.whiteColor().setStroke()
        cross.stroke()


def _image(frame: np.ndarray, width: int):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    pixels = cv2.cvtColor(small, cv2.COLOR_BGR2BGRA)
    h, w = pixels.shape[:2]
    data = Quartz.CGDataProviderCreateWithCFData(pixels.tobytes())
    return Quartz.CGImageCreate(
        w, h, 8, 32, w * 4, Quartz.CGColorSpaceCreateDeviceRGB(),
        Quartz.kCGImageAlphaNoneSkipFirst | Quartz.kCGBitmapByteOrder32Little,
        data, None, False, Quartz.kCGRenderingIntentDefault)


class MiniWindow:
    """Create, update and close from the UI thread only."""

    def __init__(self, on_close, origin: list | None = None):
        self._frame: np.ndarray | None = None
        self._ratio = 0.75
        size = (WIDTH, round(WIDTH * self._ratio))
        style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
        panel = AirMouseMiniPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            (self._place(origin, size), size), style, AppKit.NSBackingStoreBuffered, False)
        panel.setReleasedWhenClosed_(False)
        panel.setHidesOnDeactivate_(False)
        panel.setLevel_(AppKit.NSStatusWindowLevel)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setHasShadow_(True)
        video = AirMouseVideoView.alloc().initWithFrame_(((0, 0), size))
        video.setWantsLayer_(True)
        video.layer().setCornerRadius_(12.0)
        video.layer().setMasksToBounds_(True)
        video.layer().setBackgroundColor_(Quartz.CGColorCreateGenericRGB(0, 0, 0, 1))
        video.layer().setContentsGravity_("resizeAspectFill")
        close = AirMouseCloseView.alloc().initWithFrame_(
            ((8, size[1] - CLOSE - 8), (CLOSE, CLOSE)))
        close.setAutoresizingMask_(AppKit.NSViewMinYMargin)
        close.on_close = on_close
        video.addSubview_(close)
        panel.setContentView_(video)
        self.panel, self.video, self.close_view = panel, video, close
        panel.orderFrontRegardless()

    @staticmethod
    def _place(origin, size):
        """The saved spot if it is still on a screen, else the bottom right."""
        if origin and len(origin) == 2:
            rect = AppKit.NSMakeRect(origin[0], origin[1], *size)
            if any(AppKit.NSContainsRect(s.frame(), rect) for s in AppKit.NSScreen.screens()):
                return tuple(origin)
        area = AppKit.NSScreen.screens()[0].visibleFrame()
        return (area.origin.x + area.size.width - size[0] - MARGIN, area.origin.y + MARGIN)

    @property
    def origin(self) -> list[float]:
        o = self.panel.frame().origin
        return [float(o.x), float(o.y)]

    def update(self, frame: np.ndarray | None, hand_in_charge: bool) -> None:
        # While the hand drives the mouse its clicks go through to whatever is
        # underneath. The trackpad can still move or close the window otherwise.
        if self.panel.ignoresMouseEvents() != hand_in_charge:
            self.panel.setIgnoresMouseEvents_(hand_in_charge)
        if frame is None or frame is self._frame:
            return
        self._frame = frame
        ratio = frame.shape[0] / frame.shape[1]
        if abs(ratio - self._ratio) > 0.01:
            self._ratio = ratio
            self.panel.setContentSize_((WIDTH, round(WIDTH * ratio)))
        with objc.autorelease_pool():
            Quartz.CATransaction.begin()
            Quartz.CATransaction.setDisableActions_(True)
            self.video.layer().setContents_(_image(frame, WIDTH * 2))
            Quartz.CATransaction.commit()

    def close(self) -> None:
        self.close_view.on_close = None
        self.panel.orderOut_(None)
        self.panel.close()
