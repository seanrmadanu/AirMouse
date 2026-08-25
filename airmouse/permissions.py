"""macOS privacy permissions: what AirMouse needs, and whether it has it."""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

SETTINGS_URLS = {
    "camera": "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
}


@dataclass
class Permission:
    key: str
    name: str
    granted: bool
    required_for: str
    how: str

    @property
    def icon(self) -> str:
        return "OK " if self.granted else "-- "


def host_app() -> str:
    """Best guess at the app macOS will attribute the permission to."""
    exe = sys.executable
    if ".app/Contents/" in exe:
        return exe.split(".app/Contents/")[0].split("/")[-1] + ".app"
    return "your terminal app (Terminal, iTerm, VS Code, ...)"


def check_camera() -> bool:
    try:
        import cv2
    except ImportError:
        return False
    cap = cv2.VideoCapture(0)
    try:
        return bool(cap.isOpened() and cap.read()[0])
    finally:
        cap.release()


def check_accessibility() -> bool:
    try:
        from ApplicationServices import AXIsProcessTrusted
        return bool(AXIsProcessTrusted())
    except Exception:
        return False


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
        out.insert(0, Permission(
            "camera", "Camera", check_camera(),
            "Seeing your hand",
            f"System Settings > Privacy & Security > Camera, then enable {who}.",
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
        lines.append(f"[{'x' if p.granted else ' '}] {p.name} - {p.required_for}")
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
