"""macOS privacy permissions: what AirMouse needs, and whether it has it.

Camera state is read through AVFoundation rather than by trying to open the
device. Opening a camera whose authorization is still undetermined makes
OpenCV request access from inside its C++ layer, which crashes the process
("PyEval_RestoreThread: the GIL is released") when it happens on the UI
thread - precisely the situation a first-run user is in.
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

SETTINGS_URLS = {
    "camera": "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
}

AUTHORIZED = "authorized"
DENIED = "denied"
RESTRICTED = "restricted"
UNDETERMINED = "undetermined"
UNKNOWN = "unknown"

_AV_STATUS = {0: UNDETERMINED, 1: RESTRICTED, 2: DENIED, 3: AUTHORIZED}


@dataclass
class Permission:
    key: str
    name: str
    granted: bool
    required_for: str
    how: str
    status: str = UNKNOWN

    @property
    def can_prompt(self) -> bool:
        return self.status == UNDETERMINED


def host_app() -> str:
    """Best guess at the app macOS will attribute the permission to."""
    exe = sys.executable
    if ".app/Contents/" in exe:
        return exe.split(".app/Contents/")[0].split("/")[-1] + ".app"
    return "your terminal app (Terminal, iTerm, VS Code, ...)"


def camera_status() -> str:
    """Authorization state for the camera, without touching the device."""
    try:
        import AVFoundation as AV
    except ImportError:
        return UNKNOWN
    try:
        raw = AV.AVCaptureDevice.authorizationStatusForMediaType_(AV.AVMediaTypeVideo)
        return _AV_STATUS.get(int(raw), UNKNOWN)
    except Exception:
        return UNKNOWN


def camera_ready() -> bool:
    """True when opening the camera is safe. UNKNOWN counts as ready.

    If AVFoundation is unavailable we cannot tell, and refusing to start would
    be worse than letting the capture attempt fail with a clear error.
    """
    return camera_status() in (AUTHORIZED, UNKNOWN)


def request_camera_access(callback=None) -> None:
    """Ask macOS to show the camera prompt.

    Uses the asynchronous AVFoundation call so the caller's thread is never
    blocked waiting on the user, which is what makes the OpenCV path unsafe.
    """
    try:
        import AVFoundation as AV
    except ImportError:
        return

    def handler(granted: bool) -> None:
        if callback is not None:
            try:
                callback(bool(granted))
            except Exception:
                pass

    try:
        AV.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AV.AVMediaTypeVideo, handler
        )
    except Exception:
        pass


def check_camera() -> bool:
    return camera_status() == AUTHORIZED


def check_accessibility() -> bool:
    try:
        from ApplicationServices import AXIsProcessTrusted
        return bool(AXIsProcessTrusted())
    except Exception:
        return False


def _camera_how(status: str, who: str) -> str:
    if status == UNDETERMINED:
        return (f"macOS has not asked yet. Press Request access, or start AirMouse and "
                f"approve the prompt for {who}.")
    if status == DENIED:
        return (f"Access was declined. System Settings > Privacy & Security > Camera, "
                f"then enable {who}.")
    if status == RESTRICTED:
        return "Camera access is blocked by a profile or parental controls on this Mac."
    return f"System Settings > Privacy & Security > Camera, then enable {who}."


def check_all(include_camera: bool = True) -> list[Permission]:
    who = host_app()
    out = [
        Permission(
            "accessibility", "Accessibility", check_accessibility(),
            "Moving the cursor, clicking, and sending keystrokes",
            f"System Settings > Privacy & Security > Accessibility, then enable {who}.",
        )
    ]
    if include_camera:
        status = camera_status()
        out.insert(0, Permission(
            "camera", "Camera", status == AUTHORIZED, "Seeing your hand",
            _camera_how(status, who), status,
        ))
    return out


def open_settings(key: str) -> None:
    url = SETTINGS_URLS.get(key)
    if url:
        subprocess.Popen(["open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def report(include_camera: bool = True) -> str:
    lines = ["AirMouse permission check", "=" * 46, f"Running as: {host_app()}", ""]
    perms = check_all(include_camera)
    for p in perms:
        extra = f" ({p.status})" if p.key == "camera" and not p.granted else ""
        lines.append(f"[{'x' if p.granted else ' '}] {p.name}{extra} - {p.required_for}")
        if not p.granted:
            lines.append(f"      {p.how}")
    missing = [p for p in perms if not p.granted]
    lines.append("")
    if missing:
        lines.append(f"{len(missing)} permission(s) still needed.")
        lines.append("After granting, quit and relaunch AirMouse - macOS only re-reads")
        lines.append("these when the process starts.")
    else:
        lines.append("All set. Run 'airmouse run' to start.")
    return "\n".join(lines)
