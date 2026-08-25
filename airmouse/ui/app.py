"""The AirMouse window: navigation, runtime wiring, and the UI refresh loop."""
from __future__ import annotations

import tkinter as tk

from .. import config
from ..config import Settings
from ..engine.bindings import BindingStore
from ..runtime import Runtime
from ..vision.library import PoseLibrary
from . import theme
from .pages import GesturesPage, HelpPage, HomePage, SettingsPage

NAV = [
    ("home", "Home"),
    ("gestures", "Gestures"),
    ("settings", "Settings"),
    ("help", "Setup"),
]
REFRESH_MS = 33
SAVE_DEBOUNCE_MS = 600


class AirMouseApp(tk.Tk):
    def __init__(self, dry_run: bool = False):
        super().__init__()
        theme.available_font(self)
        self.title("AirMouse")
        self.configure(bg=theme.BG)
        self.geometry("1080x760")
        self.minsize(940, 680)

        self.home = config.ensure_home()
        self.settings = Settings.load()
        self.settings.control_enabled = False        # never start armed
        self.library = PoseLibrary.load()
        self.bindings = BindingStore.load()
        self.runtime = Runtime(self.settings, self.library, self.bindings, dry_run=dry_run)

        self._save_job = None
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.quit_app)
        self.bind_all("<Escape>", lambda _e: self.set_control(False))

        self.after(120, self._start_runtime)
        self.after(REFRESH_MS, self._tick)

    # ---- layout ----------------------------------------------------------
    def _build(self) -> None:
        rail = tk.Frame(self, bg=theme.PANEL, width=176)
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)

        brand = tk.Frame(rail, bg=theme.PANEL)
        brand.pack(fill="x", pady=(22, 18), padx=18)
        tk.Label(brand, text="AirMouse", bg=theme.PANEL, fg=theme.TEXT,
                 font=theme.font(17, "bold")).pack(anchor="w")
        tk.Label(brand, text="hand control", bg=theme.PANEL, fg=theme.FAINT,
                 font=theme.font(10)).pack(anchor="w")

        self._nav_buttons: dict[str, tk.Label] = {}
        for key, label in NAV:
            item = tk.Label(rail, text=label, bg=theme.PANEL, fg=theme.MUTED,
                            font=theme.font(13), anchor="w", padx=18, pady=9,
                            cursor="pointinghand")
            item.pack(fill="x")
            item.bind("<Button-1>", lambda _e, k=key: self.show(k))
            self._nav_buttons[key] = item

        foot = tk.Frame(rail, bg=theme.PANEL)
        foot.pack(side="bottom", fill="x", pady=16, padx=14)
        self.state_dot = tk.Label(foot, text="idle", bg=theme.PANEL, fg=theme.FAINT,
                                  font=theme.font(11, "bold"))
        self.state_dot.pack(anchor="w")
        tk.Label(foot, text="Esc releases control", bg=theme.PANEL, fg=theme.FAINT,
                 font=theme.font(9)).pack(anchor="w")

        outer = tk.Frame(self, bg=theme.BG)
        outer.pack(side="left", fill="both", expand=True)
        self.banner = tk.Label(outer, text="", bg=theme.WARN, fg="#20160a",
                               font=theme.font(11, "bold"), anchor="w", padx=14, pady=7,
                               wraplength=860, justify="left")
        self.content = tk.Frame(outer, bg=theme.BG, padx=22, pady=20)
        self.content.pack(fill="both", expand=True)

        self.pages = {
            "home": HomePage(self),
            "gestures": GesturesPage(self),
            "settings": SettingsPage(self),
            "help": HelpPage(self),
        }
        self.current = "home"
        self.show("home")

    def show(self, key: str) -> None:
        for page in self.pages.values():
            page.pack_forget()
        for k, item in self._nav_buttons.items():
            active = k == key
            item.configure(bg=theme.PANEL_HI if active else theme.PANEL,
                           fg=theme.TEXT if active else theme.MUTED)
        self.current = key
        page = self.pages[key]
        page.pack(fill="both", expand=True)
        page.on_show()

    def set_banner(self, text: str, kind: str = "warn") -> None:
        if not text:
            self.banner.pack_forget()
            return
        self.banner.configure(
            text=text,
            bg=theme.WARN if kind == "warn" else theme.BAD,
            fg="#20160a" if kind == "warn" else "#2a0f0f",
        )
        self.banner.pack(fill="x", before=self.content)

    # ---- runtime ---------------------------------------------------------
    def _start_runtime(self) -> None:
        self.runtime.start()
        if self.runtime.error:
            self.set_banner(self.runtime.error, "bad")
            self.show("help")

    def restart_runtime(self) -> None:
        self.set_banner("")
        self.runtime.restart()
        if self.runtime.error:
            self.set_banner(self.runtime.error, "bad")

    def toggle_control(self) -> None:
        self.set_control(not self.settings.control_enabled)

    def set_control(self, on: bool) -> None:
        if on:
            from .. import permissions
            if not permissions.check_accessibility():
                self.set_banner(
                    "AirMouse needs Accessibility permission before it can move the cursor. "
                    "Open the Setup page to grant it, then relaunch.", "bad")
                self.show("help")
                return
            if not self.runtime.started:
                self.set_banner("The camera is not running, so there is nothing to track.", "bad")
                return
            self.set_banner("")
        self.runtime.set_control(on)

    def settings_changed(self) -> None:
        self.runtime.apply_settings()
        if self._save_job is not None:
            self.after_cancel(self._save_job)
        self._save_job = self.after(SAVE_DEBOUNCE_MS, self._save_settings)

    def _save_settings(self) -> None:
        self._save_job = None
        was = self.settings.control_enabled
        self.settings.control_enabled = False        # never persist an armed state
        try:
            self.settings.save()
        finally:
            self.settings.control_enabled = was

    def save_bindings(self) -> None:
        self.bindings.save()
        self.pages["home"].build_cheatsheet()

    # ---- refresh loop ----------------------------------------------------
    def _tick(self) -> None:
        snap = self.runtime.snapshot()
        if self.runtime.error:
            self.set_banner(self.runtime.error, "bad")
        page = self.pages.get(self.current)
        if page is not None:
            try:
                page.on_tick(snap)
            except tk.TclError:
                pass
        on = self.settings.control_enabled
        self.state_dot.configure(text="in control" if on else "watching",
                                 fg=theme.GOOD if on else theme.FAINT)
        self.after(REFRESH_MS, self._tick)

    # ---- shutdown --------------------------------------------------------
    def quit_app(self) -> None:
        try:
            self.runtime.set_control(False)
            self.runtime.stop()
        finally:
            if self._save_job is not None:
                self.after_cancel(self._save_job)
            self._save_settings()
            self.destroy()


def main(dry_run: bool = False) -> int:
    app = AirMouseApp(dry_run=dry_run)
    app.mainloop()
    return 0
