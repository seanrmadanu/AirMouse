"""Command line entry point."""
from __future__ import annotations

import argparse
import sys
import time

from . import config, permissions
from .config import Settings
from .engine.bindings import BindingStore
from .vision.library import PoseLibrary


def cmd_doctor(_args) -> int:
    print(permissions.report())
    from .vision.landmarker import ensure_model
    try:
        path = ensure_model(progress=lambda m: print(m))
        size = path.stat().st_size // 1024 if path.exists() else 0
        print(f"\nHand model: {path} ({size} KB)")
    except Exception as e:
        print(f"\nHand model could not be prepared: {e}")
    print(f"Config directory: {config.HOME}")
    return 0


def cmd_list(_args) -> int:
    from .ui.pages import trigger_label
    library = PoseLibrary.load()
    bindings = BindingStore.load()
    print("Gestures\n" + "=" * 60)
    for b in bindings:
        flag = "x" if b.enabled else " "
        print(f" [{flag}] {trigger_label(b.trigger, library):32s} {b.summary}")
    if len(library):
        print("\nGestures you recorded\n" + "=" * 60)
        for name in library.names():
            p = library.poses[name]
            print(f"  {p.label:28s} {len(p.samples)} samples, radius {p.radius:.2f}")
    problems = bindings.problems()
    if problems:
        print("\nProblems\n" + "=" * 60)
        for p in problems:
            print("  " + p)
    return 0


def cmd_run(args) -> int:
    if args.headless:
        return _run_headless(args)
    from .ui.app import main as ui_main
    return ui_main(dry_run=args.dry_run)


def _run_headless(args) -> int:
    from .runtime import Runtime

    settings = Settings.load()
    settings.control_enabled = not args.watch_only
    runtime = Runtime(settings, PoseLibrary.load(), BindingStore.load(), dry_run=args.dry_run)

    if settings.control_enabled and not args.dry_run and not permissions.check_accessibility():
        print("Accessibility permission is not granted, so the cursor cannot be moved.")
        print("Run 'airmouse doctor' for the exact steps. Starting in watch-only mode.\n")
        settings.control_enabled = False

    runtime.start()
    if runtime.error:
        print(runtime.error, file=sys.stderr)
        return 1
    mode = "DRY RUN" if args.dry_run else ("CONTROLLING" if settings.control_enabled else "watching")
    print(f"AirMouse running ({mode}). Ctrl-C to stop.")
    try:
        while True:
            time.sleep(0.1)
            snap = runtime.snapshot()
            s = snap.status
            pose = s.pose_label or ("-" if s.tracking else "no hand")
            modes = ("  [" + " ".join(s.modes) + "]") if s.modes else ""
            recent = s.recent[-1] if s.recent else ""
            sys.stdout.write(
                f"\r{snap.fps:5.1f} fps  {pose:<18s}{modes:<22s} {recent[:34]:<34s}"
            )
            sys.stdout.flush()
            if runtime.error:
                print("\n" + runtime.error, file=sys.stderr)
                return 1
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        runtime.stop()
    return 0


def cmd_reset(args) -> int:
    if args.what in ("bindings", "all"):
        store = BindingStore.load()
        store.restore_defaults()
        store.save()
        print("Default gestures restored.")
    if args.what in ("poses", "all"):
        lib = PoseLibrary.load()
        n = len(lib)
        lib.poses.clear()
        lib.save()
        print(f"Deleted {n} recorded gesture(s).")
    if args.what in ("settings", "all"):
        Settings().save()
        print("Settings reset to defaults.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="airmouse",
        description="Control your Mac with webcam hand gestures.",
    )
    sub = p.add_subparsers(dest="command")

    run = sub.add_parser("run", help="start AirMouse (default)")
    run.add_argument("--headless", action="store_true", help="no window, terminal status only")
    run.add_argument("--watch-only", action="store_true",
                     help="track gestures but never touch the cursor")
    run.add_argument("--dry-run", action="store_true",
                     help="log what would happen instead of controlling the Mac")
    run.set_defaults(func=cmd_run)

    sub.add_parser("doctor", help="check permissions and the model").set_defaults(func=cmd_doctor)
    sub.add_parser("list", help="show gestures and their actions").set_defaults(func=cmd_list)

    reset = sub.add_parser("reset", help="restore defaults")
    reset.add_argument("what", choices=["bindings", "poses", "settings", "all"])
    reset.set_defaults(func=cmd_reset)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "func", None) is None:
        args = parser.parse_args(["run"] + (argv or []))
    return args.func(args)
