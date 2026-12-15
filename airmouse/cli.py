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
            pose = s.control_state
            modes = s.pose_label if not s.modes else ""
            recent = s.note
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


def cmd_diag(args) -> int:
    """Live readout of the values that decide whether a pinch becomes a click."""
    import numpy as np

    from .runtime import Runtime

    settings = Settings.load()
    settings.control_enabled = False          # never touch the cursor while diagnosing
    runtime = Runtime(settings, PoseLibrary.load(), BindingStore.load(), dry_run=True)
    runtime.start()
    if runtime.error:
        print(runtime.error, file=sys.stderr)
        return 1

    g = settings.gestures
    acc = permissions.check_accessibility()
    print("AirMouse pinch diagnostic")
    print("=" * 72)
    print(f"A pinch becomes a click only when BOTH gates pass:")
    print(f"  gate 1  thumb-index distance  <  {g.pinch_on:.2f}   (reopens above {g.pinch_off:.2f})")
    print("  gate 2  index reasonably straight or another finger extended")
    print(f"Accessibility: {'granted' if acc else 'NOT GRANTED - clicks would do nothing'}")
    print("\nPinch your thumb and index together a few times, then press Ctrl-C.\n")

    best_d, curl_at_best = 9.9, 0.0
    min_curl_while_close = 9.9
    frames = closed_frames = elig_frames = 0
    pinches: list[tuple[float, float, str]] = []      # duration, peak movement, outcome
    det = runtime.engine.pinches["pinch"]
    was_closed, was_holding, peak_move = False, False, 0.0
    try:
        while True:
            time.sleep(0.03)
            snap = runtime.snapshot()
            feat = snap.status.features
            if feat is None:
                sys.stdout.write("\r  no hand in view" + " " * 60)
                sys.stdout.flush()
                continue
            frames += 1
            d = float(feat.pinch[0])
            curl = float(feat.curls[1])
            from .vision.poses import pinch_eligible
            elig = pinch_eligible(feat, 1)
            elig_frames += elig
            if d < best_d:
                best_d, curl_at_best = d, curl
            if d < g.pinch_on:
                closed_frames += 1
                min_curl_while_close = min(min_curl_while_close, curl)

            # Track each pinch from close to release, and why it ended as it did.
            move = float(np.linalg.norm(
                np.array([feat.palm_center[0], feat.palm_center[1]])
                - runtime.engine._pinch_origin["pinch"])) / max(float(feat.scale), 1e-6)
            if det.closed and not was_closed:
                peak_move = 0.0
            if det.closed:
                peak_move = max(peak_move, move)
            if was_closed and not det.closed:
                outcome = "DRAG" if was_holding else "tap"
                pinches.append((det.last_duration, peak_move, outcome))
            was_closed, was_holding = det.closed, det.holding

            state = "HOLD" if det.holding else ("CLOSED" if det.closed else "open")
            g1 = "PASS" if d < g.pinch_on else "fail"
            g2 = "PASS" if elig else "FAIL"
            sys.stdout.write(
                f"\r  dist={d:5.2f}[{g1}] curl={curl:5.2f}[{g2}] move={move:5.2f}"
                f"/{g.drag_move_hand:.2f}  {state:6s}  taps={sum(1 for p in pinches if p[2]=='tap'):<3d}"
                f"drags={sum(1 for p in pinches if p[2]=='DRAG'):<3d}"
            )
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        runtime.stop()

    print("\n\n" + "=" * 72)
    print("Summary")
    print(f"  frames with a hand           : {frames}")
    print(f"  closest thumb-index distance : {best_d:.3f}   (needs < {g.pinch_on:.2f})")
    print(f"  index curl at that moment    : {curl_at_best:.3f}   (also accepted with another finger extended)")
    print(f"  frames passing gate 1        : {closed_frames}")
    print(f"  frames passing gate 2        : {elig_frames}")
    if closed_frames:
        print(f"  lowest index curl while close: {min_curl_while_close:.3f}")
    print()
    if pinches:
        print("  each pinch (duration / peak hand travel / outcome):")
        for i, (dur, mv, out) in enumerate(pinches[-12:], 1):
            why = "" if out == "tap" else (
                "  <- moved too far" if mv >= g.drag_move_hand else "  <- held too long")
            print(f"    {i:2d}.  {dur:5.2f}s   {mv:5.2f} hands   {out}{why}")
        taps = sum(1 for p in pinches if p[2] == "tap")
        print(f"\n  {taps} tap(s), {len(pinches)-taps} drag(s) out of {len(pinches)} pinches")
        print()
    if frames == 0:
        print("  No hand was ever detected - the click path was never reached.")
    elif best_d >= g.pinch_on:
        print(f"  DIAGNOSIS: your pinch never got below {g.pinch_on:.2f}.")
        print(f"  Raise the threshold to about {min(best_d + 0.10, 0.80):.2f}:")
        print(f"    Settings page > Gesture timing > 'Pinch closes at'")
    elif closed_frames and not elig_frames:
        print("  DIAGNOSIS: the distance was fine, but your index finger curls past the")
        print("  0.55 limit when you pinch, so it was read as a fist and ignored.")
        print(f"  Your curl while pinching was {min_curl_while_close:.2f}.")
    elif pinches and all(p[2] == "DRAG" for p in pinches):
        moved = [p[1] for p in pinches]
        print("  DIAGNOSIS: every pinch became a drag, so no click was ever sent.")
        if max(moved) >= g.drag_move_hand:
            print(f"  Your hand travelled up to {max(moved):.2f} palm lengths while pinched,")
            print(f"  past the {g.drag_move_hand:.2f} limit. Raise 'Move to start a drag' to")
            print(f"  about {max(moved) + 0.25:.2f} on the Settings page.")
        else:
            print(f"  They were held longer than {g.click_max_ms} ms. Raise 'Or hold still")
            print("  this long' on the Settings page.")
    elif not acc:
        print("  DIAGNOSIS: the pinch was detected correctly, but Accessibility is not")
        print("  granted, so the click could not be delivered. Run 'airmouse doctor'.")
    else:
        print("  Both gates passed and the pinch was detected. If clicks still do not")
        print("  land, check that you pressed 'Take control' in the app.")
    return 0


MIN_PINCH_ON = 0.24


def cmd_calibrate(args) -> int:
    """Measure this user's open and pinched hand, and set the thresholds from it."""
    import numpy as np

    from .runtime import Runtime

    settings = Settings.load()
    settings.control_enabled = False
    runtime = Runtime(settings, PoseLibrary.load(), BindingStore.load(), dry_run=True)
    runtime.start()
    if runtime.error:
        print(runtime.error, file=sys.stderr)
        return 1

    def sample(prompt: str, seconds: float = 4.0) -> list[float]:
        print(f"\n{prompt}")
        for n in (3, 2, 1):
            print(f"   {n}...", end="\r", flush=True)
            time.sleep(1.0)
        got: list[float] = []
        end = time.time() + seconds
        while time.time() < end:
            time.sleep(0.03)
            feat = runtime.snapshot().status.features
            if feat is not None:
                got.append(float(feat.pinch[0]))
            left = end - time.time()
            print(f"   measuring... {left:3.1f}s   {len(got)} samples   ", end="\r", flush=True)
        print(" " * 60, end="\r")
        return got

    print("AirMouse pinch calibration")
    print("=" * 64)
    print("Two short measurements of your own hand. Keep it in view throughout.")
    try:
        rest = sample("1/2  Hold your hand OPEN, thumb and index clearly apart.")
        pinched = sample("2/2  Now touch thumb and index fingertips together the way you would\n"
                         "     to click - a light touch, not a squeeze - and hold.")
    except KeyboardInterrupt:
        runtime.stop()
        print("\nCancelled.")
        return 1
    finally:
        runtime.stop()

    if len(rest) < 20 or len(pinched) < 20:
        print("\nNot enough samples - was your hand in view the whole time?")
        print(f"  open: {len(rest)} samples, pinched: {len(pinched)} samples")
        return 1

    open_lo = float(np.percentile(rest, 5))        # closest the open hand ever got
    pinch_hi = float(np.percentile(pinched, 95))   # widest the real pinch ever got
    print("\n" + "=" * 64)
    print(f"  open hand   : median {np.median(rest):.3f}, closest {open_lo:.3f}")
    print(f"  pinched     : median {np.median(pinched):.3f}, widest  {pinch_hi:.3f}")

    gap = open_lo - pinch_hi
    if gap <= 0.04:
        print("\n  These overlap, so no threshold can separate them reliably.")
        print("  Try again: open the hand wider, and touch the fingertips fully when")
        print("  pinching. Keep your palm facing the camera in both.")
        return 1

    # A click in use is lighter and quicker than a held calibration pinch, so
    # close well clear of the measured pinch. A threshold under MIN_PINCH_ON
    # misses ordinary fingertip contact, which is what stopped every click.
    on = max(pinch_hi + gap * 0.45, MIN_PINCH_ON)
    off = max(pinch_hi + gap * 0.75, on + 0.06)
    settings.gestures.pinch_on = round(on, 3)
    settings.gestures.pinch_off = round(off, 3)
    settings.gestures.pinch_zero = round(pinch_hi, 3)
    settings.save()
    quality = "comfortable" if gap > 0.12 else "workable, but a firmer pinch would help"
    print(f"\n  separation  : {gap:.3f}  ({quality})")
    print(f"\n  close below : {settings.gestures.pinch_on}")
    print(f"  reopen above: {settings.gestures.pinch_off}")
    print(f"\n  Saved to {config.CONFIG_PATH}")
    print("  Restart AirMouse to pick them up.")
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
    sub.add_parser("diag", help="live readout of why a pinch is or is not clicking"
                   ).set_defaults(func=cmd_diag)
    sub.add_parser("calibrate", help="measure your hand and set the pinch thresholds"
                   ).set_defaults(func=cmd_calibrate)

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
