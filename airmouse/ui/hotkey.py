"""One system-wide keyboard shortcut, registered with macOS.

Registering the shortcut needs no extra permission and keeps the keys from also
reaching the app in front, unlike watching every key press.
"""
from __future__ import annotations

import ctypes

KEY_S = 1
CONTROL, OPTION = 0x1000, 0x0800
LABEL = "Control-Option-S"

_KEYBOARD, _HOTKEY_PRESSED = 0x6B657962, 5      # 'keyb', kEventHotKeyPressed


class _EventType(ctypes.Structure):
    _fields_ = [("event_class", ctypes.c_uint32), ("kind", ctypes.c_uint32)]


class _HotKeyID(ctypes.Structure):
    _fields_ = [("signature", ctypes.c_uint32), ("ident", ctypes.c_uint32)]


_Handler = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)


class HotKey:
    def __init__(self, callback, key: int = KEY_S, modifiers: int = CONTROL | OPTION):
        self.registered = False
        self._ref = ctypes.c_void_p()
        self._handler_ref = ctypes.c_void_p()

        def handler(*_args) -> int:
            callback()
            return 0

        self._handler = _Handler(handler)       # must outlive the registration
        try:
            c = self._carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
        except OSError:
            return
        c.GetApplicationEventTarget.restype = ctypes.c_void_p
        c.InstallEventHandler.argtypes = [
            ctypes.c_void_p, _Handler, ctypes.c_ulong, ctypes.POINTER(_EventType),
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        c.RegisterEventHotKey.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, _HotKeyID, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p)]
        c.UnregisterEventHotKey.argtypes = [ctypes.c_void_p]
        c.RemoveEventHandler.argtypes = [ctypes.c_void_p]
        target = c.GetApplicationEventTarget()
        kind = _EventType(_KEYBOARD, _HOTKEY_PRESSED)
        if c.InstallEventHandler(target, self._handler, 1, ctypes.byref(kind), None,
                                 ctypes.byref(self._handler_ref)):
            return
        self.registered = c.RegisterEventHotKey(
            key, modifiers, _HotKeyID(0x41724D73, 1), target, 0, ctypes.byref(self._ref)) == 0

    def close(self) -> None:
        if self.registered:
            self._carbon.UnregisterEventHotKey(self._ref)
            self.registered = False
        if self._handler_ref:
            self._carbon.RemoveEventHandler(self._handler_ref)
            self._handler_ref = ctypes.c_void_p()
