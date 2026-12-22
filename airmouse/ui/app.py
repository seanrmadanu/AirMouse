"""The AirMouse window: navigation, runtime wiring, and the UI refresh loop."""
from __future__ import annotations

import signal
import tkinter as tk

from .. import config, permissions, screenrec
from ..config import Settings
from ..control.targets import SnapTarget
from ..engine.bindings import BindingStore
from ..runtime import Runtime
from ..vision.library import PoseLibrary
from . import theme
from .hotkey import HotKey
from .mini import MiniWindow
from .pages import GesturesPage, HelpPage, HomePage, ScrollFrame, SettingsPage
from .reach import ReachDialog

NAV = [
    ("home", "Home"),
    ("gestures", "Gestures"),
    ("settings", "Settings"),
    ("help", "Help"),
]
REFRESH_MS = 33
SAVE_DEBOUNCE_MS = 600


class AirMouseApp(tk.Tk):
    def __init__(self, dry_run: bool = False):
        super().__init__()
        theme.available_font(self)
        theme.configure_controls(self)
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
        self.mini: MiniWindow | None = None
        # Closed by hand: stay closed until control is taken again.
        self._mini_dismissed = False
        self._swipes_seen = 0
        self._mini_by_itself = False
        self.recorder = screenrec.ScreenRecorder()
        self._record_text = ""
        # Hand control inside this window, without taking control of the Mac.
        self._let_go = False            # Esc was pressed; back on the next visit or click
        self._was_front = False
        self._trusted = None
        self._hotkey_pressed = False
        self._build()
        if self.settings.mini_window:
            self.show_mini(True)
        self.bind("<MouseWheel>", ScrollFrame.handle_wheel, add="+")
        if self.tk.call("info", "commands", "::tk::PreciseScrollDeltas"):
            command = self.register(self._trackpad_scroll)
            self.tk.call("bind", self._w, "<TouchpadScroll>", f"{command} %X %Y %D")
        if self.tk.call("tk", "windowingsystem") == "x11":
            for event in ("<Button-4>", "<Button-5>"):
                self.bind(event, ScrollFrame.handle_wheel, add="+")
        self.protocol("WM_DELETE_WINDOW", self.quit_app)
        # Cmd+Q ends the process without this, with the camera still running:
        # macOS then reports a crash and nothing gets saved.
        self._quitting = False
        self.createcommand("::tk::mac::Quit", self.quit_app)
        self.bind_all("<Escape>", lambda _e: self.let_go())
        self.bind_all("<Button-1>", lambda _e: self._clicked(), add="+")
        self.hotkey = HotKey(self._on_hotkey)

        self.after(120, self._start_runtime)
        self.after(REFRESH_MS, self._tick)

    # ---- layout ----------------------------------------------------------
    def _trackpad_scroll(self, x, y, packed_delta):
        pane = ScrollFrame.under_pointer(self, int(x), int(y))
        if pane is not None and pane.canvas.yview() != (0.0, 1.0):
            _, dy = self.tk.splitlist(self.tk.call("tk::PreciseScrollDeltas", packed_delta))
            pane.canvas.yview_scroll(-int(dy), "units")

    def _build(self) -> None:
        header = tk.Frame(self, bg=theme.BG, padx=24, pady=10)
        header.pack(fill="x")
        tk.Label(header, text="AirMouse", bg=theme.BG, fg=theme.TEXT,
                 font=theme.font(18, "bold")).pack(side="left", padx=(0, 20))

        self._nav_buttons: dict[str, theme.NavItem] = {}
        for key, label in NAV:
            item = theme.NavItem(header, label, lambda k=key: self.show(k), bg=theme.BG)
            item.pack(side="left", padx=(0, 3))
            self._nav_buttons[key] = item

        self.arm_btn = theme.FlatButton(header, "Take control", self.toggle_control,
                                        kind="primary", width=15)
        self.arm_btn.pack(side="right")
        self._control_state = False
        status = tk.Frame(header, bg=theme.BG)
        status.pack(side="right", padx=(12, 12))
        self.state_dot = tk.Label(status, text="Watching", bg=theme.BG, fg=theme.MUTED,
                                  anchor="e", font=theme.font(11, "bold"))
        self.state_dot.pack(fill="x")
        self.control_detail = tk.Label(status, text="", bg=theme.BG, fg=theme.FAINT,
                                       anchor="e", font=theme.font(10), width=25)
        self.control_detail.pack(fill="x")
        tk.Frame(self, bg=theme.BORDER, height=1).pack(fill="x")

        outer = tk.Frame(self, bg=theme.BG)
        outer.pack(fill="both", expand=True)
        self.banner = tk.Label(outer, text="", bg=theme.PANEL_HI, fg=theme.TEXT,
                               font=theme.font(11, "bold"), anchor="w", padx=24, pady=8,
                               wraplength=860, justify="left")
        self.content = tk.Frame(outer, bg=theme.BG, padx=24, pady=16)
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
            item.set_selected(k == key)
        self.current = key
        page = self.pages[key]
        page.pack(fill="both", expand=True)
        page.on_show()

    def open_settings(self, section: str) -> None:
        self.pages["settings"].section = section
        self.show("settings")

    def set_banner(self, text: str, kind: str = "warn") -> None:
        if not text:
            self.banner.pack_forget()
            return
        self.banner.configure(
            text=text,
            bg=theme.PANEL_HI,
            fg=theme.MUTED if kind == "warn" else theme.TEXT,
        )
        self.banner.pack(fill="x", before=self.content)

    # ---- mini window -----------------------------------------------------
    def show_mini(self, on: bool, by_itself: bool = False) -> None:
        if not by_itself:
            self._mini_dismissed = not on
        self._mini_by_itself = on and by_itself
        if on and self.mini is None:
            # Closing is deferred: the button cannot vanish inside its own click.
            self.mini = MiniWindow(lambda: self.after(0, self.show_mini, False),
                                   self.settings.mini_origin)
        elif not on and self.mini is not None:
            self.settings.mini_origin = self.mini.origin
            self.mini.close()
            self.mini = None
        if not by_itself:
            self.settings.mini_window = on     # reopen next time only if asked for
        self.pages["home"].show_mini_state(on)
        self.settings_changed()

    # ---- runtime ---------------------------------------------------------
    def _start_runtime(self) -> None:
        self.runtime.start()
        if self.runtime.error:
            self.set_banner(self.runtime.error, "bad")
            self.open_settings("permissions")

    def restart_runtime(self) -> None:
        self.set_banner("")
        self.runtime.restart()
        if self.runtime.error:
            self.set_banner(self.runtime.error, "bad")

    def let_go(self) -> None:
        """Esc: the hand moves nothing until this window is clicked or revisited."""
        self._let_go = True
        self.runtime.engine.local_window = None
        self.set_control(False)

    def _clicked(self) -> None:
        self._let_go = False

    def _front(self) -> bool:
        return self.focus_displayof() is not None and self.state() == "normal"

    def _own_window(self, front: bool) -> tuple | None:
        """Where the hand may work without control: this window's contents."""
        if front and not self._was_front:
            self._let_go = False
        self._was_front = front
        if self._trusted is None:
            self._trusted = permissions.check_accessibility()
        if (not front or self._let_go or not self._trusted or self.settings.control_enabled
                or self.runtime.sample_sink is not None or self.runtime.engine.recorder is not None
                or self.focus_displayof().winfo_toplevel() is not self
                or self.grab_current() is not None
                or any(isinstance(w, ReachDialog) for w in self.winfo_children())):
            return None
        x, y = self.winfo_rootx(), self.winfo_rooty()
        return (x + 2, y + 2, x + self.winfo_width() - 2, y + self.winfo_height() - 2)

    # ---- screen recording ------------------------------------------------
    def _on_hotkey(self) -> None:
        self._hotkey_pressed = True     # acted on by the next tick, outside the callback

    def toggle_recording(self) -> None:
        if self.recorder.busy:
            self.recorder.stop()
            return
        if not screenrec.allowed():
            screenrec.ask()
            self.set_banner(
                "To record, turn on Terminal in System Settings > Privacy & Security > "
                "Screen & System Audio Recording, then restart AirMouse.", "bad")
            return
        try:
            self.recorder.start()
        except OSError as error:
            self.set_banner(f"Could not start recording: {error}", "bad")
            return
        self._mini_dismissed = False
        self.set_banner("")

    def _tick_recording(self, front: bool) -> None:
        if self._hotkey_pressed:
            self._hotkey_pressed = False
            self.toggle_recording()
        done = self.recorder.finished()
        if done is not None:
            if self._mini_by_itself:
                self.show_mini(False, by_itself=True)
            self.set_banner(f"Saved in Movies > AirMouse: {done.name}" if done else
                            "Nothing was recorded. Check Screen & System Audio Recording for "
                            "Terminal in System Settings > Privacy & Security.", "bad")
        if self.recorder.active:
            if not front and self.mini is None and not self._mini_dismissed:
                self.show_mini(True, by_itself=True)
            s = int(self.recorder.seconds)
            text = f"● Stop recording {s // 60}:{s % 60:02d}"
        else:
            text = "Saving..." if self.recorder.busy else "Record screen"
        if text != self._record_text:
            self._record_text = text
            self.pages["home"].show_recording(text, self.recorder.active)
            self.title("AirMouse - recording" if self.recorder.active else "AirMouse")

    def toggle_control(self) -> None:
        self.set_control(not self.settings.control_enabled)

    def set_control(self, on: bool) -> None:
        if on:
            if not permissions.check_accessibility():
                self.set_banner(
                    "AirMouse needs Accessibility permission before it can move the cursor. "
                    "Grant it in Settings > Permissions, then relaunch.", "bad")
                self.open_settings("permissions")
                return
            if not self.runtime.started:
                self.set_banner("The camera is not running, so there is nothing to track.", "bad")
                return
            self.set_banner("")
            self._mini_dismissed = False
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
        front = self._front()
        self.runtime.engine.local_window = self._own_window(front)
        local = self.runtime.engine.local
        self._tick_recording(front)
        swipes = self.runtime.engine.swipes
        if swipes != self._swipes_seen:
            self._swipes_seen = swipes
            if self.mini is None and not self._mini_dismissed:
                self.show_mini(True, by_itself=True)
        if self.mini is not None:
            self.mini.update(snap.frame, (on or local) and snap.status.tracking)
        if on != self._control_state:
            self._control_state = on
            self.arm_btn.set_text("Release control" if on else "Take control")
            self.arm_btn.set_kind("danger" if on else "primary")
        self.state_dot.configure(text=snap.status.control_state if on or local else "Watching",
                                 fg=theme.GOOD if on or local else theme.FAINT)
        self._update_snap_targets(snap.status.snap_target if on or local else None, on or local)
        detail = snap.status.note
        if not detail and on and snap.status.snap_target is not None:
            detail = f"Snapped to {snap.status.snap_target.label}"
        if snap.status.control_state == "Scrolling":
            x, y = self.winfo_pointerxy()
            target = self.winfo_containing(x, y)
            if target is not None and target.winfo_toplevel() == self:
                pane = ScrollFrame.under_pointer(self, x, y)
                if pane is None or pane.canvas.yview() == (0.0, 1.0):
                    detail = "Nothing to scroll here"
                elif not detail:
                    detail = "Over scrollable content"
        self.control_detail.configure(text=detail or ("Esc releases control" if on else
                                                    "Hand works in this window" if local else ""))
        self.after(REFRESH_MS, self._tick)

    def _update_snap_targets(self, selected: SnapTarget | None, control_on: bool) -> None:
        targets = []
        buttons = {"arm": self.arm_btn}
        if self.current == "home":
            home = self.pages["home"]
            buttons.update(mini=home.mini_btn, record=home.record_btn,
                           left=home.hand_btns["Left"], right=home.hand_btns["Right"])
        focused = self.focus_displayof() if control_on else None
        for key, widget in self._nav_buttons.items():
            selected_here = selected is not None and selected.key == key
            widget.set_snapped(selected_here)
            if focused is not None and focused.winfo_toplevel() == self and widget.winfo_viewable():
                x = widget.winfo_rootx()
                y = widget.winfo_rooty()
                targets.append(SnapTarget(str(widget.cget("text")), (
                    x, y, x + widget.winfo_width(), y + widget.winfo_height(),
                ), key))
        if focused is not None and focused.winfo_toplevel() == self:
            for key, widget in buttons.items():
                if widget.winfo_viewable():
                    x, y = widget.winfo_rootx(), widget.winfo_rooty()
                    targets.append(SnapTarget(str(widget.label.cget("text")), (
                        x, y, x + widget.winfo_width(), y + widget.winfo_height()), key))
        self.runtime.engine.pointer.snap.local_targets = tuple(targets)

    # ---- shutdown --------------------------------------------------------
    def quit_app(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        self.hotkey.close()
        self.recorder.close()
        try:
            self.runtime.set_control(False)
            self.runtime.stop()
        finally:
            if self._save_job is not None:
                self.after_cancel(self._save_job)
            if self.mini is not None:
                self.settings.mini_origin = self.mini.origin
                self.mini.close()
            self._save_settings()
            self.destroy()


def main(dry_run: bool = False) -> int:
    app = AirMouseApp(dry_run=dry_run)
    print("Screen recording is", "allowed" if screenrec.allowed() else "not allowed yet",
          "for", permissions.host_app(), flush=True)
    # The launcher asks an older copy to quit this way before starting a new one.
    signal.signal(signal.SIGTERM, lambda *_: app.after(0, app.quit_app))
    app.mainloop()
    return 0
