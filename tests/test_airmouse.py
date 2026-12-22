"""End-to-end checks for AirMouse that need no camera and touch nothing real.

Hands are synthesised with a small forward-kinematic model (airmouse.vision.
synthetic) and all output goes through Cursor/Keyboard in dry-run mode, so this
suite is safe to run at any time.

    .venv/bin/python tests/test_airmouse.py
"""
from __future__ import annotations

from concurrent.futures import Future
import itertools
import os
import sys
import time
import tempfile
from pathlib import Path

os.environ.setdefault("AIRMOUSE_HOME", tempfile.mkdtemp(prefix="airmouse-test-"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from airmouse.config import Settings
from airmouse.control.cursor import Cursor
from airmouse.control.keyboard import Keyboard, ShortcutError, parse_shortcut
from airmouse.control.screen import ScreenMapper
from airmouse.engine.actions import Action, validate
from airmouse.engine.bindings import Binding, BindingStore, Trigger
from airmouse.engine.engine import Engine
from airmouse.engine.gestures import PinchDetector, PoseStabilizer
from airmouse.engine.pointer import PointerController
from airmouse.engine.sequences import SequenceMatcher, SequenceSpec, conflicts_with
from airmouse.vision import features as F
from airmouse.vision import poses as P
from airmouse.vision import synthetic as S
from airmouse.vision.filters import Hysteresis, OneEuroFilter, StickyDeadzone
from airmouse.vision.library import PoseLibrary, RecordedPose

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    mark = "ok  " if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"  -- {detail}" if detail else ""))


def section(title: str) -> None:
    print(f"\n{title}\n" + "-" * 62)


# ---------------------------------------------------------------------------
def test_features() -> None:
    section("Feature extraction")
    base = F.extract(S.pose("peace"), "Right")
    drift = max(
        float(np.linalg.norm(F.extract(S.pose("peace", **kw), "Right").canon - base.canon))
        for kw in (dict(roll=40), dict(yaw=-30), dict(pitch=25),
                   dict(size=0.5), dict(center=(0.2, 0.8)))
    )
    check("canonical frame is pose/scale/position invariant", drift < 1e-9, f"drift={drift:.2e}")

    right = F.extract(S.pose("peace"), "Right")
    left = F.extract(S.pose("peace", mirror=True), "Left")
    d = float(np.linalg.norm(right.canon - left.canon))
    check("left and right hands fold onto each other", d < 1e-9, f"drift={d:.2e}")
    od = float(np.linalg.norm(right.descriptor() - left.descriptor()))
    check("descriptors agree across hands", od < 1e-6, f"drift={od:.2e}")


def test_poses() -> None:
    section("Pose recognition")
    hits = [(n, P.classify(F.extract(S.pose(n), "Right")).name) for n in S.POSES]
    wrong = [(a, b) for a, b in hits if a != b]
    check(f"all {len(hits)} built-in poses classify correctly", not wrong, str(wrong))

    rng = np.random.default_rng(7)
    tot = hit = 0
    for name in S.POSES:
        for _ in range(20):
            p = S.pose(name, roll=float(rng.uniform(-25, 25)), yaw=float(rng.uniform(-25, 25)),
                       size=float(rng.uniform(0.18, 0.36)),
                       center=(float(rng.uniform(.3, .7)), float(rng.uniform(.3, .7))))
            p = p + rng.normal(0, 0.005, p.shape)
            tot += 1
            hit += P.classify(F.extract(p, "Right")).name == name
    acc = hit / tot
    check("robust to realistic landmark noise", acc >= 0.95, f"{acc*100:.1f}% over {tot} trials")

    fists = [P.is_pinching(F.extract(S.pose("fist", curls=(c,)*5), "Right")) for c in (.7, .85, 1.)]
    check("a fist never reads as a pinch", not any(fists))
    check("a real pinch does", P.is_pinching(F.extract(S.pose("pinch"), "Right")))


def test_library() -> None:
    section("Recorded poses")
    rng = np.random.default_rng(11)

    def samples(name, n=40):
        out = []
        for _ in range(n):
            p = S.pose(name, roll=float(rng.uniform(-18, 18)), size=float(rng.uniform(.20, .34)))
            out.append(F.extract(p + rng.normal(0, .004, p.shape), "Right").descriptor())
        return np.stack(out)

    lib = PoseLibrary(path=Path(tempfile.mkdtemp()) / "p.json")
    for n in ("peace", "horns", "shaka"):
        lib.add(RecordedPose(f"{n}_c", n.title(), samples(n)))

    good = all(
        (lambda m: m is not None and m[0] == f"{q}_c")(
            lib.match(F.extract(S.pose(q) + rng.normal(0, .004, (21, 3)), "Right")))
        for q in ("peace", "horns", "shaka")
    )
    check("recorded poses match themselves", good)
    rejects = [lib.match(F.extract(S.pose(q), "Right")) for q in ("fist", "open_palm", "point")]
    check("unrelated poses are rejected", all(r is None for r in rejects))

    lib.save()
    check("library round-trips through disk", len(PoseLibrary.load(lib.path)) == 3)

    names = list(S.POSES)
    sets = {n: samples(n, 25) for n in names}
    intra = max(float(np.linalg.norm(X - X.mean(0), axis=1).mean()) for X in sets.values())
    inter = min(float(np.linalg.norm(sets[a].mean(0) - sets[b].mean(0)))
                for a, b in itertools.combinations(names, 2))
    check("pose classes stay well separated", inter / intra > 3.0,
          f"{inter/intra:.1f}x margin")


def test_filters() -> None:
    section("Pointer smoothing")
    AMP, FPS = 1728 / 0.56, 30
    rng = np.random.default_rng(4)
    sigma = 0.002 * AMP
    f = OneEuroFilter(1.0, 0.03)
    dz = StickyDeadzone(16.0, 1.0)
    t, dt, base = 0.0, 1 / FPS, np.array([864.0, 540.0])
    prev = None
    for _ in range(90):
        t += dt
        prev = dz(f(base + rng.normal(0, sigma, 2), t), dt).copy()
    steps = []
    for _ in range(120):
        t += dt
        y = dz(f(base + rng.normal(0, sigma, 2), t), dt).copy()
        steps.append(float(np.linalg.norm(y - prev)))
        prev = y
    shake = float(np.mean(steps))
    check("cursor is still at rest", shake < 0.5, f"{shake:.3f} px/frame")

    lag = []
    for i in range(45):
        t += dt
        tgt = base + np.array([500.0 * i / FPS, 0.0])
        lag.append(float(np.linalg.norm(dz(f(tgt + rng.normal(0, sigma, 2), t), dt) - tgt)))
    ms = float(np.mean(lag[15:])) / 500 * 1000
    check("keeps up while moving", ms < 30, f"{ms:.0f} ms lag at 500 px/s")

    h = Hysteresis(0.42, 0.58)
    states = [h.update(v) for v in (0.6, 0.5, 0.45, 0.41, 0.44, 0.5, 0.55, 0.6)]
    check("pinch hysteresis latches", states == [False]*3 + [True]*4 + [False])


def test_gestures() -> None:
    section("Gesture timing")
    st = PoseStabilizer(0.12)
    t = 0.0
    events = []
    for p in ["peace"]*2 + ["point"] + ["peace"]*6 + ["fist"]*8:
        t += 1/30
        events += st.update(p, t)
    names = [e.name for e in events if e.kind == "enter"]
    check("single-frame flicker is suppressed", "pose:point" not in names, str(names))

    pd = PinchDetector()
    t = 0.0
    got = []

    def run(d, n, move=0.0):
        nonlocal t
        for _ in range(n):
            t += 1/30
            got.extend(pd.update(d, t, True, move))

    run(0.9, 3); run(0.1, 6); run(0.9, 3)
    run(0.1, 6); run(0.9, 3)
    taps = [e.detail.get("count") for e in got if e.name == "pinch:tap"]
    check("tap then quick second tap reads as a double", taps == [1, 2], str(taps))

    # A slow, deliberate, stationary pinch must still be a click, not a drag.
    pd2 = PinchDetector()
    t2 = 0.0
    slow = []
    for d, n in ((0.9, 3), (0.1, 90), (0.9, 3)):
        for _ in range(n):
            t2 += 1/30
            slow.extend(pd2.update(d, t2, True, 0.0))
    kinds = [(e.name, e.kind) for e in slow]
    check("a slow stationary pinch is still a click",
          [k for k in kinds if k[0] == "pinch:tap"] and
          not [k for k in kinds if k[0] == "pinch:hold"], str(kinds))

    # Moving while pinched is what makes it a drag.
    pd3 = PinchDetector()
    t3 = 0.0
    drag = []
    for _ in range(3):
        t3 += 1/30
        drag.extend(pd3.update(0.9, t3, True, 0.0))
    for i in range(10):
        t3 += 1/30
        drag.extend(pd3.update(0.1, t3, True, i * 0.12))
    for _ in range(3):
        t3 += 1/30
        drag.extend(pd3.update(0.9, t3, True, 1.2))
    holds = [e.kind for e in drag if e.name == "pinch:hold"]
    check("moving while pinched becomes a drag", holds == ["enter", "exit"], str(holds))
    check("a drag does not also fire a click",
          not [e for e in drag if e.name == "pinch:tap"])


def test_sequences() -> None:
    section("Gesture chords")
    specs = [SequenceSpec("a", ("fist", "peace"))]
    m = SequenceMatcher(0.35, 4.0)
    t = 0.0
    fired = []
    for p in ("fist", "peace"):
        m.on_pose_enter(p, t)
        for k in range(5):
            fired += m.update(specs, t + 0.5 * (k + 1) / 5)
        t += 0.5
    check("a completed chord fires once", fired == ["a"], str(fired))

    m.reset()
    t = 0.0
    fired = []
    for p in ("fist", "peace"):
        m.on_pose_enter(p, t)
        for k in range(5):
            fired += m.update(specs, t + 0.2 * (k + 1) / 5)
        t += 0.2
    check("poses held too briefly do not fire", not fired)

    m.reset()
    for i, p in enumerate(("fist", "none", "peace")):
        m.on_pose_enter(p, i * 0.5)
    check("transitional shapes do not break a chord", m.update(specs, 1.6) == ["a"])
    check("prefix chords are refused",
          conflicts_with(("fist", "peace", "gun"), specs) == "a")


def test_pointer() -> None:
    section("Cursor control")
    st = Settings()
    cur = Cursor(dry_run=True)
    pc = PointerController(st.pointer, st.gestures, ScreenMapper(st.pointer.region), cur)
    t, dt = [0.0], 1/30

    def step(x, y, **kw):
        t[0] += dt
        pc.update(F.extract(S.pose("point", center=(x, y)), "Right"), t[0], dt, **kw)

    for _ in range(15):
        step(0.70, 0.45)
    before = [e for e in cur.events if e.kind == "move"][-1]
    for x in np.linspace(0.70, 0.35, 15):
        step(x, 0.45, freeze=True)
    frozen = [e for e in cur.events if e.kind == "move"][-1]
    check("freeze parks the cursor", abs(frozen.x - before.x) < 1e-6)

    n = len(cur.events)
    for _ in range(8):
        step(0.35, 0.45)
    moves = [e for e in cur.events[n:] if e.kind == "move"]
    jump = abs(moves[0].x - before.x)
    check("releasing freeze does not teleport the cursor", jump < 1.0, f"{jump:.2f} px")

    travel = {}
    for mode in (False, True):
        pc.reset()
        cur.events.clear()
        for _ in range(12):
            step(0.45, 0.45, precision=mode)
        a = [e for e in cur.events if e.kind == "move"][-1].x
        for x in np.linspace(0.45, 0.55, 40):
            step(x, 0.45, precision=mode)
        for _ in range(5):
            step(0.55, 0.45, precision=mode)
        travel[mode] = abs([e for e in cur.events if e.kind == "move"][-1].x - a)
    ratio = travel[True] / travel[False]
    check("precision mode slows the cursor", 0.2 < ratio < 0.5, f"{ratio:.2f}x")

    # Absolute mapping: the hand position decides where the cursor can go.
    mapper = pc.mapper
    w = mapper.size[0]
    expected = mapper.to_screen(0.55, 0.45)[0] - mapper.to_screen(0.45, 0.45)[0]
    fine = travel[False] / expected
    check("slow movement is scaled down for fine aiming",
          0.35 < fine < 0.6, f"{fine:.2f} of hand travel")

    pc.reset()
    cur.location = lambda: (w / 2, 400.0)
    for _ in range(10):
        step(0.50, 0.45)
    for x in np.linspace(0.50, 1.10, 8):           # a quick sweep past the region edge
        step(x, 0.45)
    for _ in range(10):
        step(1.10, 0.45)
    right = [e for e in cur.events if e.kind == "move"][-1].x
    check("a quick sweep reaches the screen edge", right >= mapper.bounds[2] - 2, f"x={right:.0f}")

    for x in np.linspace(1.10, 0.50, 60):           # slow return builds drift
        step(x, 0.45)
    for x in np.linspace(0.50, 0.30, 6):            # a fast move removes it
        step(x, 0.45)
    for x in np.linspace(0.30, 0.50, 6):
        step(x, 0.45)
    for _ in range(10):
        step(0.50, 0.45)
    home = mapper.to_screen(*F.anchor_point(F.extract(S.pose("point", center=(0.5, 0.45)), "Right"),
                                            st.pointer.anchor))[0]
    back = [e for e in cur.events if e.kind == "move"][-1].x
    check("fast movement pulls the cursor back under the hand",
          abs(back - home) < 0.08 * w, f"{back - home:+.0f} pt")

    pc.reset()
    cur.location = lambda: (640.0, 400.0)
    for _ in range(20):
        step(0.50, 0.45)
    aim = [e for e in cur.events if e.kind == "move"][-1]
    for x in (0.505, 0.51, 0.515):                  # the hand jerks as the pinch forms
        step(x, 0.45)
    jerk = [e for e in cur.events if e.kind == "move"][-1].x - aim.x
    pc.rewind(t[0])
    last = [e for e in cur.events if e.kind == "move"][-1]
    check("rewinding a click returns to the aim before the jerk",
          jerk > 3 and abs(last.x - aim.x) < 1.0,
          f"jerk {jerk:+.1f} pt, after rewind {last.x - aim.x:+.1f} pt")

    knuckle = F.anchor_point(F.extract(S.pose("point", center=(0.5, 0.5)), "Right"))
    pinched = F.anchor_point(F.extract(S.pose("pinch", center=(0.5, 0.5)), "Right"))
    check("the knuckle anchor does not move when the index bends to pinch",
          float(np.linalg.norm(knuckle - pinched)) < 1e-9)


def test_snap_click() -> None:
    from airmouse.control.targets import SnapTarget, TargetSnap

    section("Button snapping and pinch release")
    help_target = SnapTarget("Help", (100, 100, 170, 124))
    settings_target = SnapTarget("Settings", (100, 76, 170, 96))
    snap = TargetSnap()
    snap.local_targets = (help_target, settings_target)
    check("ambiguous aim between buttons does not snap", snap.select((125, 98)) is None)
    check("approaching a clear button snaps immediately", snap.select((94, 114)) == help_target)
    check("wobble near a selected button retains it", snap.select((80, 115)) == help_target)
    check("aiming inside the next button switches", snap.select((126, 86)) == settings_target)
    check("steering away releases the target", snap.select((40, 40)) is None)
    check("a small button within 30pt of the aim snaps",
          snap.select((72, 116)) == help_target)
    row = [SnapTarget(f"B{i}", (100 + 40 * i, 300, 130 + 40 * i, 324)) for i in range(4)]
    hop = TargetSnap()
    hop.local_targets = tuple(row)
    hop.select((115, 312))
    check("moving just past a button hops to its neighbor",
          hop.select((136, 312)) == row[1], str(hop.selected))

    section("Pointed scrolling")
    st = Settings()
    pc = PointerController(st.pointer, st.gestures, ScreenMapper(st.pointer.region), Cursor(dry_run=True))
    up = pc.scroll_rate(F.extract(S.pose("peace"), "Right"))
    down = pc.scroll_rate(F.extract(S.pose("peace", roll=180), "Right"))
    level = pc.scroll_rate(F.extract(S.pose("peace", roll=90), "Right"))
    toward = pc.scroll_rate(F.extract(S.pose("peace", pitch=-80), "Right"))
    check("two fingers pointing up scroll up", up > 1000, f"{up:+.0f}/s")
    check("two fingers pointing down scroll down", down < -1000, f"{down:+.0f}/s")
    check("fingers held level do not scroll", level == 0, f"{level:+.0f}/s")
    check("fingers aimed at the camera do not scroll", abs(toward) < 300, f"{toward:+.0f}/s")
    tilt = pc.scroll_rate(F.extract(S.pose("peace", roll=40), "Right"))
    check("a gentler tilt scrolls slower", 0 < tilt < up, f"{tilt:+.0f}/s")

    st = Settings()
    st.control_enabled = True
    cur = Cursor(dry_run=True)
    eng = Engine(st, PoseLibrary(), BindingStore(), cur, Keyboard(dry_run=True))
    target = SnapTarget("Help", (710, 430, 790, 470))
    eng.pointer.snap.local_targets = (target,)
    eng.mapper.bounds = (0, 0, 1500, 900)
    cur.location = lambda: (735, 455)
    t = 0.0

    def sample(pose, center=(0.5, 0.5)):
        nonlocal t
        t += 1 / 30
        return eng.process(F.extract(S.pose(pose, center=center), "Right"), t)

    check("pointing snaps the cursor to the button", sample("point").snap_target == target)
    sample("pinch")
    sample("pinch", (0.55, 0.5))
    sample("pinch")
    sample("point")
    presses = [(e.x, e.y) for e in cur.events if e.kind == "press"]
    clicks = [e for e in cur.events if e.kind == "click"]
    check("pinch wobble still clicks the snapped target", presses == [target.center] and len(clicks) == 1)

    sample("pinch")
    for _ in range(7):
        sample("pinch", (0.75, 0.5))
    check("deliberate travel can still drag from a button", cur.held_buttons == {"left"})
    eng.process(None, t + 1 / 30)
    check("tracking loss releases the drag and clears the target",
          not cur.held_buttons and eng.status.snap_target is None)

    settings = Settings.from_dict({"version": Settings().version, "gestures": {
        "pinch_zero": 0.33, "pinch_on": 0.37, "pinch_off": 0.42,
    }})
    g = settings.gestures
    check("calibrated contact displays zero",
          all(g.display_pinch_distance(value) == 0 for value in (0.25, 0.27, 0.30, 0.33)))
    check("calibration preserves the open-hand gap",
          abs(g.display_pinch_distance(0.50) - 0.17) < 1e-8)
    replay = PinchDetector(on_below=g.pinch_on, off_above=g.pinch_off)
    samples = (0.50, 0.38, 0.27, 0.33, 0.30, 0.46)
    events = [event.name for i, value in enumerate(samples)
              for event in replay.update(value, i * 0.04)]
    check("recorded distance range yields one tap on opening", events == ["pinch:tap"])

    detector = PinchDetector()
    detector.update(0.12, 1.0)
    events = detector.update(0.9, 1.1, eligible=False)
    check("a registered pinch can open during a pose change",
          [event.name for event in events] == ["pinch:tap"])
    near_threshold = PinchDetector(on_below=0.26, off_above=0.38)
    near_threshold.update(0.27, 1.0, snapped=True)
    events = near_threshold.update(0.44, 1.1, snapped=True)
    check("snapped target accepts the recorded borderline pinch",
          [event.name for event in events] == ["pinch:tap"])
    detector.update(0.12, 2.0)
    detector.cancel(2.1)
    check("canceling a pinch never produces a later click", not detector.update(0.9, 2.2))


def test_click_reliability() -> None:
    section("Pinch click reliability")
    old = Settings.from_dict({"version": 5, "gestures": {
        "pinch_on": 0.15, "pinch_off": 0.23, "pinch_zero": 0.14},
        "pointer": {"pointer_gain": 2.0, "anchor": "index"}})
    g = old.gestures
    check("upgrading drops a firm-pinch calibration that blocked clicks",
          (g.pinch_on, g.pinch_off, g.pinch_zero) == (0.35, 0.44, 0.0)
          and old.pointer.anchor == "finger", f"{g.pinch_on}/{g.pinch_off}")

    detector = PinchDetector(on_below=g.pinch_on, off_above=g.pinch_off)
    samples = (0.52, 0.40, 0.31, 0.33, 0.29, 0.38, 0.48)
    events = [e.name for i, v in enumerate(samples) for e in detector.update(v, i * 0.04)]
    check("default thresholds click on a light fingertip touch", events == ["pinch:tap"], str(events))

    bent = F.extract(S.hand(curls=(0.3, 0.62, 1, 1, 1), pinch_with="index"), "Right")
    fist = F.extract(S.pose("fist"), "Right")
    check("a bent index reaching the thumb still counts as a pinch",
          P.pinch_eligible(bent, 1), f"index curl {bent.curls[1]:.2f}")
    check("a fist never counts as a pinch", not P.pinch_eligible(fist, 1),
          f"index curl {fist.curls[1]:.2f}")

    st = Settings()
    st.control_enabled = True
    cur = Cursor(dry_run=True)
    cur.location = lambda: (640.0, 400.0)
    eng = Engine(st, PoseLibrary(), BindingStore(), cur, Keyboard(dry_run=True))
    eng.mapper.bounds = (0, 0, 1280, 832)
    eng.window_title_bar = lambda point: Future()
    t = 0.0

    def feed(pose, x=0.5, index=None, middle=None, middle_curl=None):
        nonlocal t
        t += 1 / 30
        hand = F.extract(S.pose(pose, center=(x, 0.5)), "Right")
        if index is not None:
            hand.pinch[0] = index
        if middle is not None:
            hand.pinch[1] = middle
        if middle_curl is not None:
            hand.curls[2] = middle_curl
        return eng.process(hand, t)

    for _ in range(20):
        feed("point")
    aim = cur.position
    for x in (0.505, 0.51, 0.515):
        feed("point", x)
    feed("pinch", 0.515)
    feed("pinch", 0.515)
    feed("point", 0.515)
    presses = [(e.x, e.y) for e in cur.events if e.kind == "press"]
    check("the click lands where the cursor was before the fingers moved",
          len(presses) == 1 and abs(presses[0][0] - aim[0]) < 1.0,
          f"aim {aim[0]:.0f}, press {presses[0][0] if presses else None}")

    # Fingertip pointing: the tip drifts as the finger bends toward the thumb.
    cur.events.clear()
    for _ in range(15):
        feed("point", 0.6, index=0.75)
    aim = cur.position
    for gap, x in ((0.66, 0.61), (0.57, 0.62), (0.49, 0.63), (0.41, 0.64)):
        feed("point", x, index=gap)
    held = cur.position
    feed("point", 0.645, index=0.30)
    feed("point", 0.645, index=0.30)
    feed("point", 0.645, index=0.60)
    press = next((e.x for e in cur.events if e.kind == "press"), None)
    check("the cursor holds while a pinch closes and clicks on the aim",
          abs(held[0] - aim[0]) < 3 and press is not None and abs(press - aim[0]) < 3,
          f"drift while closing {held[0] - aim[0]:+.1f}, press {press}")

    cur.events.clear()
    feed("point", 0.515, index=0.2, middle=0.8)
    for _ in range(12):
        feed("point", 0.515, index=0.2, middle=0.8)
    feed("point", 0.515, index=0.2, middle=0.2, middle_curl=0.2)   # middle drifts in late
    feed("point", 0.515, index=0.6, middle=0.6)
    clicks = [(e.kind, e.button) for e in cur.events if e.kind == "click"]
    check("a late middle finger does not turn a held click into a window grip",
          clicks == [("click", "left")], str(clicks))

    cur.events.clear()
    feed("point", 0.515, index=0.1, middle=0.1, middle_curl=0.2)    # window grip
    feed("point", 0.515, index=0.6, middle=0.1, middle_curl=0.2)    # drop it
    feed("point", 0.515, index=0.6, middle=0.3, middle_curl=0.9)    # middle curls, rests near thumb
    feed("point", 0.515, index=0.2, middle=0.3, middle_curl=0.9)
    feed("point", 0.515, index=0.6, middle=0.3, middle_curl=0.9)
    clicks = [(e.kind, e.button) for e in cur.events if e.kind == "click"]
    check("a curled middle finger near the thumb cannot block later clicks",
          clicks == [("click", "left")], str(clicks))


def test_partial_release() -> None:
    section("Partial pinch release")

    def taps(gaps):
        det = PinchDetector("pinch", 0.35, 0.44)
        return sum(e.name == "pinch:tap" for i, g in enumerate(gaps) for e in det.update(g, i / 30))

    check("two clicks count when the fingers only part a little",
          taps([.6, .3, .25, .25, .38, .39, .39, .39, .28, .25, .25, .6]) == 2)
    check("one noisy frame inside a pinch is not a second click",
          taps([.6, .3, .25, .25, .40, .25, .26, .39, .25, .6]) == 1)


def test_index_only_pointing() -> None:
    section("Pointing with the index alone")
    st = Settings()
    st.control_enabled = True
    cur = Cursor(dry_run=True)
    cur.location = lambda: (300.0, 400.0)
    eng = Engine(st, PoseLibrary(), BindingStore(), cur, Keyboard(dry_run=True))
    t = 0.0

    def feed(x, middle, ring=0.75, pinky=0.6, gap=0.14):
        nonlocal t
        t += 1 / 30
        f = F.extract(S.pose("point", center=(x, 0.7)), "Right")
        # Measured on a real hand: the thumb lies on the folded middle finger.
        f.curls = np.array([0.5, 0.12, middle, ring, pinky])
        f.pinch[0], f.pinch[1] = 1.1, gap
        eng.process(f, t)

    for _ in range(10):
        feed(0.5, 0.53)
    start = cur.position[0]
    for x in np.linspace(0.5, 0.75, 20):
        feed(x, 0.53)
    moved = abs(cur.position[0] - start)
    check("the cursor moves with the thumb resting on the middle finger", moved > 200, f"{moved:.0f} pt")
    check("and nothing is clicked", not [e for e in cur.events if e.kind != "move"])

    # Folding the middle finger onto the thumb while starting to point.
    def clicks():
        return [e.button for e in cur.events if e.kind == "press"]

    for _ in range(5):
        feed(0.75, 0.40, ring=0.2, pinky=0.2, gap=0.9)
    for _ in range(25):
        feed(0.75, 0.53)
    check("a thumb that stays on the middle finger lets go without a click",
          not eng.pinches["pinch2"].closed and not clicks())
    feed(0.75, 0.53, gap=0.9)
    check("and lifting it afterwards does not click", not clicks())

    for folded in (False, True):
        cur.events.clear()
        shape = dict(ring=0.75, pinky=0.6) if folded else dict(ring=0.2, pinky=0.2)
        for _ in range(20):
            feed(0.75, 0.45, gap=0.9, **shape)
        for gap in (0.7, 0.5, 0.3, 0.25, 0.25, 0.3, 0.6, 0.9):
            feed(0.75, 0.62 if folded else 0.45, gap=gap, **shape)
        check(f"thumb to middle right-clicks with the other fingers {'folded' if folded else 'open'}",
              clicks() == ["right"], str(clicks()))

    cur.events.clear()
    for gap in (0.9, 0.9, 0.9, 0.13, 0.9, 0.9):
        feed(0.75, 0.6, gap=gap)
    check("one noisy frame while pointing is not a right click", not clicks(), str(clicks()))

    # The index often brushes the thumb on the way to the middle finger.
    def pinch(index, middle):
        nonlocal t
        t += 1 / 30
        f = F.extract(S.pose("point", center=(0.75, 0.7)), "Right")
        f.curls = np.array([0.3, 0.35, 0.45, 0.2, 0.2])
        f.pinch[0], f.pinch[1] = index, middle
        eng.process(f, t)

    cur.events.clear()
    for _ in range(20):
        pinch(0.9, 0.9)
    for index, middle in ((0.5, 0.6), (0.34, 0.42), (0.33, 0.25), (0.33, 0.2), (0.33, 0.2), (0.6, 0.7), (0.9, 0.9)):
        pinch(index, middle)
    check("a right click is not taken for a left click when the index is close",
          clicks() == ["right"], str(clicks()))
    cur.events.clear()
    for _ in range(20):
        pinch(0.9, 0.9)
    for index, middle in ((0.5, 0.6), (0.3, 0.42), (0.25, 0.36), (0.25, 0.36), (0.6, 0.7), (0.9, 0.9)):
        pinch(index, middle)
    check("a left click with the middle finger close stays a left click",
          clicks() == ["left"], str(clicks()))


def test_two_fingers() -> None:
    section("Two fingers")
    st = Settings()
    st.control_enabled = True
    cur = Cursor(dry_run=True)
    cur.location = lambda: (600.0, 400.0)
    eng = Engine(st, PoseLibrary(), BindingStore(), cur, Keyboard(dry_run=True))
    t = 0.0

    def feed(pose, x=0.6, apart=None):
        nonlocal t
        t += 1 / 30
        f = F.extract(S.pose(pose, center=(x, 0.7)), "Right")
        if apart is not None:
            f.raw[12, 0] = f.raw[8, 0] + apart * f.scale
            f.raw[12, 1] = f.raw[8, 1]
        return eng.process(f, t)

    for _ in range(30):
        feed("point")
    aim = cur.position
    for i in range(20):
        status = feed("peace", 0.6 + i * 0.01, apart=0.9)
    check("raising the middle finger holds the cursor at once", cur.position == aim, f"{aim} {cur.position}")
    check("a V sign does not scroll", not [e for e in cur.events if e.kind == "scroll"])
    check("and says how to scroll", "join" in status.control_state, status.control_state)
    for i in range(20):
        status = feed("peace", 0.7, apart=0.3)
    check("joining the fingers scrolls", bool([e for e in cur.events if e.kind == "scroll"])
          and status.control_state == "Scrolling", status.control_state)
    check("without moving the cursor", cur.position == aim)


def test_scroll_down_rough_tracking() -> None:
    section("Scrolling down with rough tracking")
    st = Settings()
    st.control_enabled = True
    cur = Cursor(dry_run=True)
    cur.location = lambda: (600.0, 400.0)
    eng = Engine(st, PoseLibrary(), BindingStore(), cur, Keyboard(dry_run=True))
    rng = np.random.default_rng(4)
    t = 0.0
    for _ in range(20):
        t += 1 / 30
        eng.process(F.extract(S.pose("point", center=(0.6, 0.6)), "Right"), t)
    aim = cur.position
    for i in range(90):
        t += 1 / 30
        if i > 15 and i % 9 in (0, 1, 2):          # the hand drops out for 0.1 s
            eng.process(None, t)
            continue
        f = F.extract(S.pose("peace", center=(0.6, 0.4), roll=170), "Right")
        f.raw[12, :2] = f.raw[8, :2] + np.array([0.3 * f.scale, 0.0])
        if i > 15:                                  # curls wander, thumb passes the index
            f.curls = np.clip(np.array([0.4, 0.25, 0.3, 0.5, 0.45]) + rng.normal(0, 0.1, 5), 0, 1)
            f.pinch[0] = 0.25 if i % 7 == 0 else 0.8
        eng.process(f, t)
    dy = [e.dy for e in cur.events if e.kind == "scroll"]
    check("a downward scroll keeps going through dropouts", len(dy) > 75 and max(dy) < 0, f"{len(dy)} of 90 frames")
    check("the cursor stays put meanwhile", cur.position == aim)
    check("and nothing is clicked", not [e for e in cur.events if e.kind == "press"])
    for _ in range(20):
        t += 1 / 30
        eng.process(None, t)
    n = len([e for e in cur.events if e.kind == "scroll"])
    for _ in range(10):
        t += 1 / 30
        eng.process(None, t)
    check("taking the hand away stops the scroll", len([e for e in cur.events if e.kind == "scroll"]) == n)


def test_scroll_down_hidden_fingers() -> None:
    section("Scrolling down with the other fingers hidden")
    # Measured from a recorded hand: pointed down, the folded ring finger and
    # pinky read as straight and the thumb as touching, like "four" or a pinch.
    def run():
        st = Settings()
        st.control_enabled = True
        cur = Cursor(dry_run=True)
        cur.location = lambda: (600.0, 400.0)
        keys = Keyboard(dry_run=True)
        eng = Engine(st, PoseLibrary(), BindingStore(), cur, keys)
        rng = np.random.default_rng(7)
        t = 0.0
        for _ in range(20):
            t += 1 / 30
            eng.process(F.extract(S.pose("point", center=(0.6, 0.6)), "Right"), t)
        n = len(cur.events)
        aim = cur.position
        for i in range(150):
            t += 1 / 30
            f = F.extract(S.pose("four", center=(0.6, 0.4), roll=172), "Right")
            f.curls = np.clip(np.array([0.5, 0.08, 0.07, 0.18, 0.27]) + rng.normal(0, 0.05, 5), 0, 1)
            f.pinch[:2] = np.array([0.20, 0.30]) + rng.normal(0, 0.12, 2)
            eng.process(f, t)
        return cur, keys, aim, cur.events[n:], eng, t

    cur, keys, aim, events, eng, t = run()
    dy = [e.dy for e in events if e.kind == "scroll"]
    check("five seconds of pointing down scrolls down throughout", len(dy) > 135 and max(dy) < 0,
          f"{len(dy)} of 150 frames")
    check("with no clicks", not [e for e in events if e.kind == "press"])
    check("no cursor movement", cur.position == aim)
    check("and no window switching", not keys.events)
    n = len(cur.events)
    for _ in range(30):
        t += 1 / 30
        eng.process(F.extract(S.pose("point", center=(0.6, 0.6)), "Right"), t)
    check("pointing again ends the scroll",
          not [e for e in cur.events[n + 10:] if e.kind == "scroll"])
    f = F.extract(S.pose("four", center=(0.6, 0.6)), "Right")
    check("an upright hand is not mistaken for it", not P.two_fingers_down(f) and not P.two_fingers_down(f, True))


def test_pointing_glitches() -> None:
    section("Glitches while pointing with the thumb tucked")
    st = Settings()
    st.control_enabled = True
    cur = Cursor(dry_run=True)
    cur.location = lambda: (600.0, 400.0)
    eng = Engine(st, PoseLibrary(), BindingStore(), cur, Keyboard(dry_run=True))
    t, held = 0.0, 0
    for i in range(90):
        t += 1 / 30
        f = F.extract(S.pose("point", center=(0.5 + 0.002 * i, 0.6)), "Right")
        # Recorded: one frame shows the middle finger up, another the thumb away.
        f.curls = np.array([0.4, 0.05, 0.54, 0.62, 0.56])
        f.pinch[:2] = 1.4, 0.24
        if i == 40:
            f.curls[2] = 0.10
            f.pinch[1] = 1.89
        if i == 60:
            f.pinch[1] = 0.86
        s = eng.process(f, t)
        held += i > 50 and s.two_fingers
    check("a glitch frame does not leave the cursor held", held == 0, f"{held} frames")
    check("nor right-click", not [e for e in cur.events if e.kind in ("press", "click")])


def test_primary_hand() -> None:
    section("Mouse hand")
    from airmouse.vision.primary import PrimaryHand

    def hand(x, side):
        return F.extract(S.pose("point", center=(x, 0.6), mirror=side == "Left"), side)

    pick = PrimaryHand("Right")
    check("the other hand alone does not steer", pick.pick([hand(0.3, "Left")], 0.0) is None and pick.ignored)
    got = [pick.pick([hand(0.3, "Left"), hand(0.7, "Right")][::1 if i % 2 else -1], 0.1 + i / 30) for i in range(20)]
    check("with both hands up the right one steers", all(g.palm_center[0] > 0.45 for g in got))
    got = [pick.pick([hand(0.3, "Left"), hand(0.7, "Left" if i % 3 else "Right")], 1 + i / 30) for i in range(20)]
    check("a mislabelled hand keeps control", all(g.palm_center[0] > 0.45 and g.handedness == "Right" for g in got))
    pick.set_side("Left")
    g = pick.pick([hand(0.3, "Left"), hand(0.7, "Right")], 2.0)
    check("switching hands moves control over", g.handedness == "Left" and g.palm_center[0] < 0.45)
    # The left hand got picked up first under a wrong label.
    pick = PrimaryHand("Right")
    pick.pick([hand(0.3, "Right")], 0.0)
    for i in range(30):
        g = pick.pick([hand(0.3, "Left"), hand(0.7, "Right")], 0.03 + i / 30)
    check("control returns to the right hand after a wrong start", g.palm_center[0] > 0.45)
    check("old settings start tracking both hands",
          Settings.from_dict({"version": 8, "camera": {"max_hands": 1}}).camera.max_hands == 2)


def test_arrow_shortcuts() -> None:
    section("Desktop shortcut keys")
    import Quartz
    from airmouse.control import keyboard as K
    mods, key = K.parse_shortcut("ctrl+right")
    flags = K.arrow_flags(mods)
    check("ctrl+arrow carries the flags macOS needs to switch desktops",
          key in K.ARROWS and flags & Quartz.kCGEventFlagMaskControl
          and flags & Quartz.kCGEventFlagMaskSecondaryFn and flags & Quartz.kCGEventFlagMaskNumericPad)


def test_swipe() -> None:
    section("Open-hand swipe")
    st = Settings()
    st.control_enabled = True
    cur, kb = Cursor(dry_run=True), Keyboard(dry_run=True)
    eng = Engine(st, PoseLibrary(), BindingStore(), cur, kb)
    t = 0.0

    def hold(pose, x, frames=1):
        nonlocal t
        for _ in range(frames):
            t += 1 / 30
            eng.process(F.extract(S.pose(pose, center=(x, 0.5)), "Right"), t)

    hold("open_palm", 0.7, 10)
    before = cur.position
    for x in np.linspace(0.7, 0.3, 8):
        hold("open_palm", x)
    hold("open_palm", 0.3, 65)
    keys = [e.detail for e in kb.events]
    check("an open hand swept right to left goes to the next desktop", keys == ["ctrl+right"], str(keys))
    check("the cursor stays put during a swipe", cur.position == before)
    kb.events.clear()
    for x in np.linspace(0.3, 0.7, 8):
        hold("open_palm", x)
    check("sweeping back goes to the previous desktop",
          [e.detail for e in kb.events] == ["ctrl+left"], str([e.detail for e in kb.events]))
    kb.events.clear()
    for x in np.linspace(0.7, 0.35, 11):            # the hand drifts back, no pause
        hold("open_palm", x)
    check("the return stroke right after a swipe does not swipe back", not kb.events,
          str([e.detail for e in kb.events]))

    def waves(first, last, pause, count=4):
        """The same swipe again and again, bringing the open hand back each time."""
        nonlocal t
        t += 5
        kb.events.clear()
        hold("open_palm", first, 10)
        for _ in range(count):
            for x in np.linspace(first, last, 7):
                hold("open_palm", x)
            hold("open_palm", last, pause)
            for x in np.linspace(last, first, 10):      # people come back slower
                hold("open_palm", x)
            hold("open_palm", first, pause)
        return [e.detail for e in kb.events]

    for pause, words in ((0, "without pausing"), (8, "pausing at each end"), (25, "looking at each desktop")):
        keys = waves(0.7, 0.3, pause)
        check(f"four swipes left, {words}, never swipe back", keys == ["ctrl+right"] * 4, str(keys))
        keys = waves(0.3, 0.7, pause)
        check(f"four swipes right, {words}, never swipe back", keys == ["ctrl+left"] * 4, str(keys))

    # Tracking often drops out mid-wave; the return stroke still must not count.
    t += 5
    kb.events.clear()
    hold("open_palm", 0.7, 10)
    for x in np.linspace(0.7, 0.3, 7):
        hold("open_palm", x)
    hold("fist", 0.3, 10)
    for _ in range(10):
        t += 1 / 30
        eng.process(None, t)
    for x in np.linspace(0.3, 0.7, 10):
        hold("open_palm", x)
    keys = [e.detail for e in kb.events]
    check("losing the hand between strokes does not let the return swipe back",
          keys == ["ctrl+right"], str(keys))

    # Bring the hand back, rest, then wave the other way on purpose.
    t += 5
    kb.events.clear()
    hold("open_palm", 0.5, 10)
    for x in list(np.linspace(0.5, 0.2, 6)) + list(np.linspace(0.2, 0.5, 9)):
        hold("open_palm", x)
    hold("open_palm", 0.5, 10)
    for x in np.linspace(0.5, 0.85, 6):
        hold("open_palm", x)
    keys = [e.detail for e in kb.events]
    check("a wave the other way after the hand is back still works",
          keys == ["ctrl+right", "ctrl+left"], str(keys))

    # Changing direction after a run, with no rest: first moving into place.
    waves(0.7, 0.3, 4, count=3)
    kb.events.clear()
    for x in list(np.linspace(0.7, 0.45, 11)) + list(np.linspace(0.45, 0.85, 7)):
        hold("open_palm", x)
    keys = [e.detail for e in kb.events]
    check("after three swipes, moving over and waving the other way goes the other way",
          keys == ["ctrl+left"], str(keys))
    for start, end, sweep, wanted in ((0.7, 0.3, "ctrl+right", "ctrl+left"),
                                      (0.3, 0.7, "ctrl+left", "ctrl+right")):
        waves(start, end, 4, count=3)
        for x in np.linspace(start, end, 7):
            hold("open_palm", x)
        kb.events.clear()
        hold("open_palm", end, 12)                  # stop where the run ended
        for _ in range(2):
            for x in np.linspace(end, start, 7):    # wave the other way from there
                hold("open_palm", x)
            hold("open_palm", start, 4)
            for x in np.linspace(start, end, 10):
                hold("open_palm", x)
            hold("open_palm", end, 4)
        keys = [e.detail for e in kb.events]
        check(f"reversing after a run of {sweep} never goes {sweep} again",
              sweep not in keys and wanted in keys, str(keys))

    t += 5
    kb.events.clear()
    hold("point", 0.7, 10)
    for x in np.linspace(0.7, 0.3, 8):
        hold("point", x)
    check("pointing and moving does not swipe", not kb.events)
    kb.events.clear()
    hold("three", 0.7, 10)
    for x in np.linspace(0.7, 0.3, 8):
        hold("three", x)
    check("three fingers no longer swipe", not kb.events)

    # A real wave pivots at the wrist: the fingertips cross, the palm stays.
    kb.events.clear()
    hold("open_palm", 0.5, 12)
    palm = S.pose("open_palm", center=(0.5, 0.5))
    base = F.extract(palm, "Right")
    for turn in np.linspace(-0.55, 0.55, 6):
        t += 1 / 30
        f = F.extract(palm, "Right")
        f.raw = base.raw.copy()
        f.raw[[8, 12, 16, 20], 0] -= turn * f.scale * 1.6
        eng.process(f, t)
    check("a wrist wave with a still palm swipes", [e.detail for e in kb.events] == ["ctrl+right"],
          str([e.detail for e in kb.events]))

    # Relaxed fingers while pointing must not count as an open hand.
    for c in (0.25, 0.35, 0.45):
        f = F.extract(S.pose("point", center=(0.5, 0.5)), "Right")
        f.curls = np.array([0.4, 0.06, c, c, c])
        check(f"pointing with relaxed fingers ({c}) keeps the cursor live", not eng._open_hand(f))

    # Aiming by tilting the finger alone, palm still.
    f = F.extract(S.pose("point", center=(0.5, 0.5)), "Right")
    left, right = f.raw.copy(), f.raw.copy()
    left[8, 0] = left[5, 0] - 0.5 * f.scale
    right[8, 0] = right[5, 0] + 0.5 * f.scale
    ends = []
    for raw in (left, right):
        f.raw = raw
        ends.append(F.anchor_point(f, "finger")[0])
    check("tilting the finger moves the aim 2.5x as far as the fingertip",
          abs((ends[1] - ends[0]) / f.scale - 2.5) < 0.05)

    d = Path(tempfile.mkdtemp())
    old = BindingStore(path=d / "b.json")
    old.bindings = [b for b in old.bindings if not b.ident.startswith("swipe")]
    old.save()
    check("existing setups gain the swipe gestures",
          {"swipe_left", "swipe_right"} <= {b.ident for b in BindingStore.load(d / "b.json")})
    store = BindingStore.load(d / "b.json")
    store.remove("swipe_left")
    store.save()
    check("a deleted built-in gesture stays deleted",
          "swipe_left" not in {b.ident for b in BindingStore.load(d / "b.json")})


def test_wave_hold() -> None:
    section("Cursor parked during a wave")
    st = Settings()
    st.control_enabled = True
    cur, kb = Cursor(dry_run=True), Keyboard(dry_run=True)
    eng = Engine(st, PoseLibrary(), BindingStore(), cur, kb)
    t = 0.0

    def feed(x, curls=None, y=0.5):
        nonlocal t
        t += 1 / 30
        f = F.extract(S.pose("point" if curls is None else "open_palm", center=(x, y)), "Right")
        if curls is not None:
            f.curls = np.array(curls)
        eng.process(f, t)

    is_open, bent = (0.05,) * 5, (0.05, 0.41, 0.24, 0.15, 0.12)
    blurred = (0.05, 0.26, 0.50, 0.58, 0.73)        # one misread frame looks like pointing
    for _ in range(20):
        feed(0.55)
    aimed = cur.position
    for i, c in enumerate((0.8, 0.6, 0.45, 0.3)):   # the hand opens and drifts
        feed(0.56 + i * 0.01, (0.3, 0.1, c, c, c))
    feed(0.60, is_open)
    feed(0.60, is_open)
    check("opening the hand puts the cursor back where it was aimed",
          np.hypot(*np.subtract(cur.position, aimed)) < 3, f"{aimed} -> {cur.position}")
    parked, moved = cur.position, 0.0
    for _ in range(3):                              # waves with bad frames in every stroke
        for a, b in ((0.60, 0.30), (0.30, 0.60)):
            for i, x in enumerate(np.linspace(a, b, 9)):
                feed(x, blurred if i in (3, 4) else bent if i in (5, 6) else is_open)
                moved = max(moved, float(np.hypot(*np.subtract(cur.position, parked))))
    for _ in range(6):                              # tracking lost, then back half closed
        t += 1 / 30
        eng.process(None, t)
    for x in np.linspace(0.60, 0.45, 5):
        feed(x, bent)
        moved = max(moved, float(np.hypot(*np.subtract(cur.position, parked))))
    check("the cursor never moves during waves with blurred or lost frames",
          moved == 0.0, f"{moved:.0f} px")
    check("the waves still switch desktops", "ctrl+right" in [e.detail for e in kb.events])
    feed(0.45, is_open)
    for _ in range(5):
        feed(0.45)
    check("pointing again does not make the cursor jump",
          np.hypot(*np.subtract(cur.position, parked)) < 3)
    for x in np.linspace(0.45, 0.55, 8):
        feed(x)
    check("pointing again moves the cursor", np.hypot(*np.subtract(cur.position, parked)) > 50)
    feed(0.55, is_open)
    feed(0.55, is_open)
    parked = cur.position
    for x in np.linspace(0.55, 0.40, 26):           # relaxed pointing, not clearly folded
        feed(x, (0.4, 0.06, 0.3, 0.3, 0.3))
    # Between swipes the hand relaxes and the thumb nears the middle finger.
    for kind, gaps in (("right", (0.6, 0.15)), ("left", (0.15, 0.6))):
        for _ in range(4):
            feed(0.45, is_open)
        cur.events.clear()
        for gap in (0.5, gaps, gaps, gaps, gaps, gaps, 0.6, 0.6, 0.6):
            t += 1 / 30
            f = F.extract(S.pose("open_palm", center=(0.45, 0.5)), "Right")
            f.curls = np.array((0.2, 0.3, 0.33, 0.28, 0.25))
            f.pinch[:2] = gap
            eng.process(f, t)
        check(f"a hand relaxing between swipes does not {kind}-click",
              not [e for e in cur.events if e.kind != "move"], str(cur.events))
    for _ in range(8):
        feed(0.45)
    for gap in (0.8, 0.8, 0.8, 0.1, 0.1, 0.1, 0.8, 0.8):
        t += 1 / 30
        f = F.extract(S.pose("point", center=(0.45, 0.5)), "Right")
        f.pinch[:2] = (0.8, gap)
        f.curls[2] = 0.4
        eng.process(f, t)
    check("right click works again straight after pointing",
          [e.button for e in cur.events if e.kind == "click"] == ["right"], str(cur.events[-4:]))
    feed(0.55, is_open)
    feed(0.55, is_open)
    parked = cur.position
    for x in np.linspace(0.55, 0.40, 26):
        feed(x, (0.4, 0.06, 0.3, 0.3, 0.3))
    check("a relaxed pointing hand gets the cursor back within a moment",
          np.hypot(*np.subtract(cur.position, parked)) > 20)


def test_follow_area() -> None:
    section("Active area that follows the hand")

    def rig(follow=True, at=(640.0, 416.0)):
        st = Settings()
        st.pointer.follow_hand = follow
        cur = Cursor(dry_run=True)
        cur.location = lambda: at
        pc = PointerController(st.pointer, st.gestures, ScreenMapper(st.pointer.region), cur)
        pc.mapper.bounds = (0, 0, 1280, 832)
        return pc, cur

    clock = [0.0]

    def step(pc, x, y, palm, **kw):
        clock[0] += 1 / 30
        f = F.extract(S.pose("point", center=(x, y), size=palm), "Right")
        pc.update(f, clock[0], 1 / 30, snapping=kw.pop("snapping", True), **kw)

    # The same real movement (in palm lengths) must cross the screen anywhere.
    for name, palm, place in (("close", 0.20, (0.5, 0.55)), ("across the desk", 0.10, (0.35, 0.6)),
                              ("far back", 0.05, (0.7, 0.4)), ("across the room", 0.035, (0.25, 0.65))):
        pc, cur = rig()
        cx, cy = place
        for _ in range(20):
            step(pc, cx, cy, palm)
        start = cur.position
        reach = []
        for ux, uy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            for k in list(np.linspace(0, 1, 9)) + [1] * 6:
                step(pc, cx + ux * 1.7 * palm * k, cy + uy * 1.6 * palm * k, palm)
            reach.append(cur.position)
            for k in list(np.linspace(1, 0, 9)):
                step(pc, cx + ux * 1.7 * palm * k, cy + uy * 1.6 * palm * k, palm)
        check(f"{name}: showing the hand leaves the cursor where it was",
              np.hypot(start[0] - 640, start[1] - 416) < 2, str(start))
        check(f"{name}: a small comfortable movement reaches every edge",
              reach[0][0] < 5 and reach[1][0] > 1274 and reach[2][1] < 5 and reach[3][1] > 826,
              str([tuple(round(v) for v in p) for p in reach]))

    pc, cur = rig(follow=False)
    for x in [0.5] * 10 + list(np.linspace(0.5, 0.5 + 1.7 * 0.05, 9)):
        step(pc, x, 0.4, 0.05)
    check("turned off, the area stays where it was set",
          pc.mapper.region == Settings().pointer.region)

    # Leaning back with the finger on one spot changes the area, not the cursor.
    pc, cur = rig()
    for _ in range(30):
        step(pc, 0.5, 0.5, 0.20)
    rest, width = cur.position, pc.mapper.region[2] - pc.mapper.region[0]
    f0 = F.anchor_point(F.extract(S.pose("point", center=(0.5, 0.5), size=0.20), "Right"), "finger")
    drift = 0.0
    for palm in list(np.linspace(0.20, 0.10, 45)) + [0.10] * 60:
        probe = F.anchor_point(F.extract(S.pose("point", center=(0.5, 0.5), size=palm), "Right"), "finger")
        step(pc, 0.5 + f0[0] - probe[0], 0.5 + f0[1] - probe[1], palm)
        drift = max(drift, float(np.hypot(*np.subtract(cur.position, rest))))
    now = pc.mapper.region[2] - pc.mapper.region[0]
    check("leaning back shrinks the area without moving the cursor",
          drift < 3 and 0.4 < now / width < 0.65, f"drift {drift:.1f} px, area {now / width:.2f}x")

    # Held poses park the cursor; coming back must not jump, wherever the hand went.
    parked = cur.position
    for x in np.linspace(0.5, 0.8, 20):
        step(pc, x, 0.5, 0.10, freeze=True)
    held = cur.position
    step(pc, 0.8, 0.5, 0.10)
    step(pc, 0.8, 0.5, 0.10)
    check("the cursor stays put when the hand moves while it is held",
          held == parked and np.hypot(*np.subtract(cur.position, parked)) < 2)

    # Turning back from an edge responds at once.
    for x in list(np.linspace(0.8, 1.1, 10)) + [1.1] * 5:
        step(pc, x, 0.5, 0.10)
    edge = cur.position[0]
    for x in np.linspace(1.1, 1.07, 4):
        step(pc, x, 0.5, 0.10)
    check("turning back from the screen edge moves the cursor at once",
          edge > 1274 and cur.position[0] < edge - 30, f"{edge:.0f} -> {cur.position[0]:.0f}")

    st = Settings()
    st.pointer.region_palm, st.pointer.follow_hand = 0.12, False
    back = Settings.from_dict(st.to_dict()).pointer
    check("the calibrated distance and the switch are saved",
          back.region_palm == 0.12 and not back.follow_hand)


def test_zoom() -> None:
    section("Finding a hand from far away")
    from airmouse.vision.zoom import FULL, Zoom
    z, t = Zoom(), 0.0

    def see(center, palm=0.0, n=1):
        nonlocal t
        out = []
        for _ in range(n):
            t += 1 / 30
            z.update(center, palm, t)
            out.append(z.window)
        return out

    check("a hand near the camera uses the full picture", set(see((0.5, 0.5), 0.20, 30)) == {FULL})
    check("a brief loss does not start a search", set(see(None, n=10)) == {FULL})
    looks = see(None, n=60)
    check("a lost hand is searched for in parts, and in full every other frame",
          looks.count(FULL) >= 28 and len(set(looks)) >= 10, f"{len(set(looks))} places")
    while z.window == FULL:
        see(None)
    check("one doubtful sighting is not enough", not z.accept(0.95) and not z.accept(0.95) and z.accept(0.95))
    see((0.62, 0.45), 0.03)
    left, top, size = z.window
    check("a far hand is magnified and in the middle",
          size < 0.4 and abs(left + size / 2 - 0.62) < 0.01 and abs(top + size / 2 - 0.45) < 0.01)
    steady = {see((0.62 + 0.04 * np.sin(i / 5), 0.45), 0.03)[0] for i in range(60)}
    check("small movements keep the same view", len(steady) == 1)
    see((0.80, 0.45), 0.03)
    check("the view follows a hand that moves away", z.window[0] > left + 0.1)
    see((0.5, 0.5), 0.20)
    check("coming close goes back to the full picture", z.window == FULL)


def test_own_window() -> None:
    section("Hand control inside the AirMouse window")
    lib = PoseLibrary()
    binds = BindingStore()
    binds.add(Binding("mine", Trigger("pose:peace"), [Action("app.launch", {"app": "Safari"})], "Safari"))
    st = Settings()
    cur, kb = Cursor(dry_run=True), Keyboard(dry_run=True)
    where = [(1200.0, 80.0)]
    cur.location = lambda: where[0]
    eng = Engine(st, lib, binds, cur, kb)
    eng.mapper.bounds = (0, 0, 1280, 832)
    ran = []
    eng.runner.run_all = lambda actions: ran.extend(a.type for a in actions)
    box = (200, 150, 900, 650)
    t = 0.0

    def feed(pose="point", x=0.5, y=0.5, n=1, gap=None):
        nonlocal t
        for _ in range(n):
            t += 1 / 30
            f = F.extract(S.pose(pose, center=(x, y)), "Right")
            if gap is not None:
                f.pinch[:2] = gap
            eng.process(f, t)

    feed(n=20)
    check("without control and outside the window nothing moves", not cur.events)
    eng.local_window = box
    feed("open_palm", n=10)
    feed("fist", n=10)
    check("a hand that does not point stays out of it", not cur.events and not eng.local)
    for x in np.linspace(0.1, 0.9, 12):
        feed(x=x, y=0.9)
    for x in np.linspace(0.9, 0.1, 12):
        feed(x=x, y=0.1)
    pts = np.array([(e.x, e.y) for e in cur.events])
    check("pointing moves the cursor, only inside the window",
          len(pts) > 10 and pts[:, 0].min() >= 200 and pts[:, 0].max() <= 900
          and pts[:, 1].min() >= 150 and pts[:, 1].max() <= 650,
          f"x {pts[:, 0].min():.0f}-{pts[:, 0].max():.0f}, y {pts[:, 1].min():.0f}-{pts[:, 1].max():.0f}")
    check("the whole window is within reach", np.ptp(pts[:, 0]) > 650, f"{np.ptp(pts[:, 0]):.0f}")
    feed(n=6)
    for gap in ((0.8, 0.8), (0.1, 0.8), (0.1, 0.8), (0.1, 0.8), (0.8, 0.8), (0.8, 0.8)):
        feed(gap=gap)
    check("a pinch clicks there", ran == ["mouse.click"], str(ran))
    ran.clear()
    for x in np.linspace(0.8, 0.2, 7):
        feed("open_palm", x=x)
    feed("peace", n=15)
    check("swipes and custom shapes do nothing there", not ran and not kb.events, str(ran))
    feed(n=10)
    cur.moved_by_user = lambda: True                # the trackpad takes over
    n = len(cur.events)
    feed(x=0.3, n=30)
    check("using the trackpad pauses the hand", not eng.local and len(cur.events) == n)
    cur.moved_by_user = lambda: False
    feed(n=60)
    check("the hand comes back afterwards", eng.local)
    eng.local_window = None
    n = len(cur.events)
    for x in np.linspace(0.2, 0.8, 10):
        feed(x=x)
    check("leaving the window lets go at once", not eng.local and len(cur.events) == n)
    eng.local_window = box
    feed(n=10)
    eng.set_control(True)
    check("taking control opens up the whole screen",
          not eng.local and eng.mapper.size[0] > 700 and not eng.pointer.snap.own_window)


def _gathered(center=(0.5, 0.5)) -> np.ndarray:
    pts = S.pose("open_palm", center=center)
    wrist, palm = pts[0].copy(), pts[9] - pts[0]
    meet = wrist + palm * 1.6
    for chain in F.FINGER_CHAINS.values():
        chain = list(chain)
        base, tip = pts[chain[0]].copy(), meet + (pts[chain[0]] - (wrist + palm)) * 0.12
        out = np.array([base[0] - wrist[0], 0, -0.03])
        for i, k in enumerate(chain):
            f = i / (len(chain) - 1)
            pts[k] = base + (tip - base) * f + out * np.sin(np.pi * f) * 0.3
    return pts


def test_signs() -> None:
    section("Trackpad signs")
    from airmouse.engine.shapes import SIGNS, read

    def run(frames, setup=None):
        eng, cur, kb = Engine(Settings(), PoseLibrary(), BindingStore(), Cursor(dry_run=True),
                              Keyboard(dry_run=True)), None, None
        eng.mapper.bounds = (0, 0, 1280, 832)
        eng.set_control(True)
        if setup:
            setup(eng)
        ran = []
        real = eng.runner.run_all
        eng.runner.run_all = lambda actions: ran.extend(a.type for a in actions)
        t = 0.0
        for pts, n in frames:
            for _ in range(n):
                t += 1 / 30
                eng.process(F.extract(pts, "Right"), t)
        return ran, eng

    point = S.pose("point")
    fist = dict(curls=(0.0, 1.0, 1.0, 1.0, 1.0))
    thumbs = {}
    for roll in range(-180, 180, 5):
        name = read(F.extract(S.hand(**fist, roll=float(roll)), "Right"))
        thumbs.setdefault(name, []).append(roll)
    check("a thumb is read in four directions, with gaps between",
          {"sign:thumb_up", "sign:thumb_down", "sign:thumb_left", "sign:thumb_right", None} == set(thumbs),
          str({k: len(v) for k, v in thumbs.items()}))
    want = {"sign:thumb_up": "system.look_up", "sign:thumb_down": "trackpad.smart_zoom",
            "sign:thumb_left": "system.back", "sign:thumb_right": "system.forward"}
    for sign, action in want.items():
        rolls = thumbs[sign]
        hand = S.hand(**fist, roll=float(rolls[len(rolls) // 2]))
        ran, _ = run([(point, 15), (hand, 60), (point, 15)])
        check(f"{SIGNS[sign][1]} does its action once", ran == [action], str(ran))
    ran, _ = run([(point, 15), (S.pose("pinky_up"), 40), (point, 15), (S.pose("pinky_up"), 40)])
    check("little finger opens Notification Center, again after letting go",
          ran == ["system.notifications"] * 2, str(ran))
    ran, _ = run([(point, 15), (S.pose("pinky_up"), 8), (point, 15)])
    check("a sign shown briefly does nothing", not ran, str(ran))

    def lift(y0, y1, steps=6, x1=0.5):
        return [(S.pose("open_palm", center=(0.5, y0)), 15)] + [
            (S.pose("open_palm", center=(0.5 + (x1 - 0.5) * k / steps, y0 + (y1 - y0) * k / steps)), 1)
            for k in range(1, steps + 1)] + [(S.pose("open_palm", center=(x1, y1)), 10)]
    check("raising the open hand shows Mission Control",
          run(lift(0.95, 0.5))[0] == ["system.mission_control"], str(run(lift(0.95, 0.5))[0]))
    check("lowering it shows App Exposé", run(lift(0.5, 0.95))[0] == ["system.app_expose"])
    check("there and back is one gesture",
          run(lift(0.95, 0.5) + lift(0.5, 0.95)[1:])[0] == ["system.mission_control"])
    check("slowly moving the open hand does nothing", not run(lift(0.95, 0.5, 45))[0])

    g = _gathered()
    check("gathered fingertips are recognised", read(F.extract(g, "Right")) == "gathered")
    ran, _ = run([(S.pose("open_palm"), 15), (g, 25), (S.pose("open_palm"), 20)])
    check("open hand to gathered opens Apps, and nothing on opening again", ran == ["system.apps"], str(ran))
    ran, _ = run([(point, 15), (g, 20), (S.pose("open_palm"), 20)])
    check("gathered to open shows the desktop", ran == ["system.show_desktop"], str(ran))

    twist = [(point, 10), (S.pose("shaka"), 20)] + [(S.pose("shaka", roll=-3.0 * k), 1) for k in range(1, 16)]
    ran, eng = run(twist + [(point, 15)])
    names = [n for n, _ in eng.runner.trackpad.events]
    turned = sum(v for n, v in eng.runner.trackpad.events if n == "rotate")
    check("twisting thumb and little finger rotates, then ends",
          not ran and names[0] == "rotate began" and names[-1] == "rotate ended" and 30 < abs(turned) < 60,
          f"{turned:.0f} degrees")

    def off(eng):
        eng.bindings.get("notifications").enabled = False
    ran, eng = run([(point, 15), (S.pose("pinky_up"), 40)], off)
    check("a sign switched off does nothing", not ran and not eng.signs.holding)

    # Everything Sean already uses, held for two seconds each.
    ran = []
    for name in ("point", "peace", "fist", "horns", "open_palm", "pinch", "ok", "three", "four", "gun"):
        ran += [a for a in run([(point, 10), (S.pose(name), 60), (point, 10)])[0] if not a.startswith("mouse.")]
    check("the everyday shapes never trigger a sign", not ran, str(ran))


def test_two_hand_zoom() -> None:
    section("Two-hand zoom")

    def hands(eng, t, x1, x2, g1=0.1, g2=0.1):
        out = []
        for x, side, gap in ((x1, "Right", g1), (x2, "Left", g2)):
            f = F.extract(S.pose("ok", center=(x, 0.6), mirror=side == "Left"), side)
            f.pinch[0] = gap
            out.append(f)
        eng.process(out[0], t, out[1])

    def fresh():
        cur = Cursor(dry_run=True)
        eng = Engine(Settings(), PoseLibrary(), BindingStore(), cur, Keyboard(dry_run=True))
        eng.mapper.bounds = (0, 0, 1280, 832)
        eng.set_control(True)
        return eng, cur

    eng, cur = fresh()
    t = 0.0
    def step(*a):
        nonlocal t
        t += 1 / 30
        hands(eng, t, *a)
    for _ in range(10):
        step(0.55, 0.45, 0.8, 0.8)
    for k in range(6):
        step(0.55 + 0.01 * k, 0.45, 0.1, 0.8)       # the mouse hand pinches first and drifts
    for k in range(20):
        step(0.6 + 0.015 * k, 0.45 - 0.015 * k)
    grown = sum(np.log1p(v) for _, v in eng.runner.trackpad.events)
    check("moving pinched hands apart zooms in", grown > 0.5, f"x{np.exp(grown):.1f}")
    n = len(eng.runner.trackpad.events)
    for k in range(20):
        step(0.9 - 0.015 * k, 0.15 + 0.015 * k)
    back = sum(np.log1p(v) for _, v in eng.runner.trackpad.events[n:])
    check("bringing them together zooms out", back < -0.5, f"x{np.exp(back):.1f}")
    for _ in range(12):
        step(0.6, 0.45, 0.1, 0.8)                    # the other hand lets go first
    for _ in range(3):
        step(0.6, 0.45, 0.8, 0.8)
    check("it never clicks, drags or scrolls", not [e for e in cur.events if e.kind != "move"],
          str([e.kind for e in cur.events if e.kind != "move"][:4]))
    check("letting go ends the zoom", eng.runner.trackpad.events[-1][0] == "zoom ended")
    for g in (0.1, 0.1, 0.1, 0.8, 0.8):
        step(0.6, 0.45, g, 1.2)
    check("clicking works again afterwards", any(e.kind == "press" for e in cur.events))
    eng, cur = fresh()
    eng.bindings.get("zoom").enabled = False
    for k in range(20):
        step(0.6, 0.45)
    check("zoom can be switched off", not eng.runner.trackpad.events)


def test_recording() -> None:
    section("Screen recording")
    from airmouse import screenrec
    folder = Path(tempfile.mkdtemp()) / "AirMouse"
    name = screenrec.new_path(folder).name
    check("recordings get plain names", all(c.isalnum() or c in "-." for c in name), name)
    # Stands in for the macOS recorder: writes its file when told to stop.
    fake = "import signal,sys,time\nsignal.signal(signal.SIGINT, lambda *a: (open(sys.argv[1],'w').write('x'), sys.exit(0)))\nprint('up', flush=True)\ntime.sleep(20)"
    rec = screenrec.ScreenRecorder(folder, (sys.executable, "-c", fake))
    rec.start()
    time.sleep(0.6)
    check("it reports that it is recording", rec.active and rec.finished() is None)
    rec.stop()
    done = None
    for _ in range(50):
        done = rec.finished()
        if done is not None:
            break
        time.sleep(0.05)
    check("stopping leaves the finished file", bool(done) and done.exists() and not rec.busy, str(done))
    rec = screenrec.ScreenRecorder(folder / "empty", (sys.executable, "-c", "pass"))
    rec.start()
    rec._process.wait(timeout=10)
    check("a recorder that saves nothing is reported", rec.finished() is False)


def test_mini_window() -> None:
    section("Mini camera window")
    from airmouse.ui.mini import _image
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, :, 2] = 255
    image = _image(frame, 512)
    import Quartz
    check("the video keeps its shape", (Quartz.CGImageGetWidth(image), Quartz.CGImageGetHeight(image)) == (512, 384))
    st = Settings()
    check("the mini window starts closed", not st.mini_window)
    st.mini_window, st.mini_origin = True, [12.0, 34.0]
    back = Settings.from_dict(st.to_dict())
    check("it comes back where it was left", back.mini_window and back.mini_origin == [12.0, 34.0])


def test_window_grab() -> None:
    section("Three-fingertip window grab")
    settings = Settings()
    settings.control_enabled = True
    cursor = Cursor(dry_run=True)
    keyboard = Keyboard(dry_run=True)
    engine = Engine(settings, PoseLibrary(), BindingStore(), cursor, keyboard)
    from airmouse.control.targets import title_bar_contains

    bounds = (100, 100, 700, 500)
    check("title-bar hit accepts the top strip and excludes window content",
          title_bar_contains((250, 114), bounds) and not title_bar_contains((250, 165), bounds))
    locations = []
    title_bar = Future()

    def lookup(point):
        locations.append(point)
        return title_bar

    engine.window_title_bar = lookup
    t = 0.0

    def feed(index, middle, x=0.45):
        nonlocal t
        t += 1 / 30
        hand = F.extract(S.pose("point", center=(x, 0.45)), "Right")
        hand.pinch[:2] = index, middle
        hand.curls[2] = 0.4
        return engine.process(hand, t)

    feed(0.8, 0.8)
    start = next((ev.x, ev.y) for ev in reversed(cursor.events) if ev.kind == "move")
    cursor.events.clear()
    feed(0.8, 0.10)
    status = feed(0.10, 0.10)
    check("adding index to a middle pinch forms a window grip without clicking",
          status.control_state == "Window grip held" and not cursor.held_buttons)
    feed(0.10, 0.10, 0.64)
    check("movement asks for a title bar at the original cursor point", locations == [start])
    check("a pending title-bar check cannot press the mouse", not cursor.held_buttons)
    title_bar.set_result(True)
    status = feed(0.10, 0.10, 0.66)
    check("confirmed grip holds the left button for a window drag",
          status.control_state == "Moving window" and cursor.held_buttons == {"left"})
    feed(0.10, 0.10, 0.69)
    feed(0.8, 0.10)
    feed(0.8, 0.8)
    buttons = [(event.kind, event.button) for event in cursor.events
               if event.kind in ("press", "release", "click")]
    check("lifting either finger drops the window with no trailing right-click",
          buttons == [("press", "left"), ("release", "left")], str(buttons))

    cursor.events.clear()
    title_bar = Future()
    title_bar.set_result(False)
    feed(0.10, 0.10)
    feed(0.10, 0.10, 0.65)
    feed(0.10, 0.10, 0.66)
    feed(0.8, 0.8)
    feed(0.8, 0.8)
    check("a grip away from a title bar sends no mouse button event",
          all(event.kind == "move" for event in cursor.events))

    cursor.events.clear()
    feed(0.8, 0.10)
    feed(0.8, 0.10)
    feed(0.8, 0.8)
    check("a middle-only pinch still right-clicks",
          [(event.kind, event.button) for event in cursor.events if event.kind == "click"]
          == [("click", "right")])

    title_bar = Future()
    title_bar.set_result(True)
    feed(0.10, 0.10)
    feed(0.10, 0.10, 0.66)
    assert cursor.held_buttons == {"left"}
    engine.process(None, t + 1 / 30)
    feed(0.10, 0.10, 0.65)
    check("losing tracking drops the window and requires reopening", not cursor.held_buttons)


def test_actions() -> None:
    section("Actions and bindings")
    for spec in ("cmd+c", "cmd+shift+4", "ctrl+alt+delete", "f5", "playpause"):
        parse_shortcut(spec)
    bad = 0
    for spec in ("cmd+", "+c", "", "cmd++c", "zzz"):
        try:
            parse_shortcut(spec)
        except ShortcutError:
            bad += 1
    check("shortcut parser accepts valid and rejects malformed", bad == 5, f"{bad}/5 rejected")
    check("bad shortcut is caught", validate(Action("key.shortcut", {"keys": "cmd+nope"})))
    check("bare URL scheme is caught", validate(Action("url.open", {"url": "https://"})))
    check("valid action passes", validate(Action("url.open", {"url": "https://x.com"})) is None)

    store = BindingStore(path=Path(tempfile.mkdtemp()) / "b.json")
    check("defaults cover the mouse and the trackpad", len(store) == 19, f"{len(store)} bindings")
    store.add(Binding("bad", Trigger("pose:four"),
                      [Action("key.shortcut", {"keys": "cmd+bogus"})], "Bad"))
    check("problems are surfaced", any("bogus" in p for p in store.problems()))
    store.save()
    check("bindings round-trip", len(BindingStore.load(store.path)) == len(store))


def test_engine() -> None:
    section("Full pipeline")
    rng = np.random.default_rng(5)
    st = Settings()
    st.control_enabled = True
    cur, kb = Cursor(dry_run=True), Keyboard(dry_run=True)
    lib, binds = PoseLibrary(), BindingStore()

    samples = []
    for _ in range(40):
        p = S.pose("shaka", roll=float(rng.uniform(-15, 15)), size=float(rng.uniform(.22, .32)))
        samples.append(F.extract(p + rng.normal(0, .004, p.shape), "Right").descriptor())
    lib.add(RecordedPose("hang_loose", "Hang Loose", np.stack(samples)))
    binds.add(Binding("u1", Trigger("pose:hang_loose"),
                      [Action("key.shortcut", {"keys": "cmd+shift+4"})], "Screenshot"))
    binds.add(binds.new_sequence_binding(("three", "gun"),
                                         [Action("app.launch", {"app": "Safari"})], "Safari"))

    eng = Engine(st, lib, binds, cur, kb, ScreenMapper(st.pointer.region))
    t = [0.0]

    def hold(pose, secs, center=(0.5, 0.45)):
        for _ in range(int(secs * 30)):
            t[0] += 1/30
            eng.process(F.extract(S.pose(pose, center=center), "Right"), t[0])

    hold("point", 0.3)
    kb.events.clear()
    hold("shaka", 0.6)
    check("a recorded pose is recognised and fires",
          eng.status.source == "custom" and any(e.detail == "cmd+shift+4" for e in kb.events),
          f"{eng.status.pose} @ {eng.status.confidence:.2f}")

    hold("point", 0.4)
    eng.runner.log.clear()
    hold("three", 0.6)
    hold("gun", 0.6)
    check("a chord fires its action", any("Safari" in x for x in eng.runner.log))

    cur.events.clear()
    hold("point", 0.4)
    hold("pinch", 0.2); hold("point", 0.2)          # a quick tap
    hold("pinch", 0.2); hold("point", 0.4)          # a second soon after -> double
    presses = [(e.button, e.count) for e in cur.events if e.kind == "press"]
    check("click and double click fire",
          presses == [("left", 1), ("left", 2)], str(presses))

    check("double click is confirmed", eng.status.note == "Double click")

    # A slow, deliberate pinch is what a real user does, and must still click.
    cur.events.clear()
    hold("pinch", 0.8); hold("point", 0.3)
    presses = [(e.button, e.count) for e in cur.events if e.kind == "press"]
    check("a slow stationary pinch still clicks", presses == [("left", 1)], str(presses))

    # Movement is what makes it a drag instead.
    cur.events.clear()
    drag_seen = False
    for i in range(30):
        t[0] += 1/30
        eng.process(F.extract(S.pose("pinch", center=(0.45 + 0.006 * i, 0.45)), "Right"), t[0])
        drag_seen = drag_seen or ("drag" in eng.status.modes and bool(cur.held_buttons))
    check("moving while pinched starts a drag", drag_seen)

    st2 = Settings(); st2.control_enabled = True
    st2.gestures.scroll_style = "drag"
    cur2 = Cursor(dry_run=True)
    eng2 = Engine(st2, PoseLibrary(), BindingStore(), cur2, Keyboard(dry_run=True),
                  ScreenMapper(st2.pointer.region))
    tt = 0.0
    for _ in range(15):
        tt += 1/30
        eng2.process(F.extract(S.pose("peace", center=(0.5, 0.40)), "Right"), tt)
    cur2.events.clear()
    for y in np.linspace(0.40, 0.58, 18):
        tt += 1/30
        eng2.process(F.extract(S.pose("peace", center=(0.5, y)), "Right"), tt)
    dy = sum(e.dy for e in cur2.events if e.kind == "scroll")
    check("hand down scrolls content down", dy > 0, f"dy={dy:+d}")

    check("scroll output is confirmed", eng2.status.control_state == "Scrolling" and eng2.status.note == "Scroll sent")
    tt += 1/30
    transient = eng2.process(F.extract(S.pose("fist"), "Right"), tt)
    check("one noisy frame preserves the active scroll pose",
          transient.pose == "peace" and transient.control_state == "Scrolling")

    held_mid_drag = bool(cur.held_buttons)
    for _ in range(5):
        t[0] += 1/30
        eng.process(None, t[0])
    check("losing the hand releases every held button",
          held_mid_drag and not cur.held_buttons and not eng.status.modes,
          f"held before={held_mid_drag}")

    check("hand loss reports waiting and release",
          eng.status.control_state == "Waiting for hand" and eng.status.note == "Button released")
    eng.set_control(False)
    check("disarming releases everything", not cur.held_buttons and not eng.active_modes)


def test_scroll_lock() -> None:
    section("Nothing opens while scrolling")
    st = Settings()
    st.control_enabled = True
    cur = Cursor(dry_run=True)
    cur.location = lambda: (600.0, 400.0)
    eng = Engine(st, PoseLibrary(), BindingStore(), cur, Keyboard(dry_run=True))
    t = 0.0

    def show(pose, frames, **kw):
        nonlocal t
        for _ in range(frames):
            t += 1 / 30
            eng.process(F.extract(S.pose(pose, center=(0.6, 0.6), **kw), "Right"), t)

    def presses():
        return len([e for e in cur.events if e.kind == "press"])

    show("point", 15)
    show("peace", 20)
    check("two joined fingers scroll", any(e.kind == "scroll" for e in cur.events))
    aim = cur.position
    # Recorded: turning the hand over reads as pinches and fists for a while.
    for pose in ("pinch", "point", "pinch", "fist", "pinch", "point", "fist"):
        show(pose, 3 if pose != "point" else 1)
    check("turning the hand over does not click", presses() == 0, f"{presses()} clicks")
    check("or move the cursor", cur.position == aim)
    show("point", 8)
    check("pointing again unlocks", not eng.status.scroll_lock)
    show("pinch", 4)
    show("point", 4)
    check("and the next pinch clicks", presses() == 1, f"{presses()} clicks")
    show("peace", 20)
    for _ in range(45):
        t += 1 / 30
        eng.process(None, t)
    check("losing the hand for a while unlocks too", not eng._scroll_lock)


def test_prediction() -> None:
    from airmouse.control.targets import ClickHabits, SnapTarget, TargetSnap
    section("Guessing the intended control")

    def snap_with(*targets):
        snap = TargetSnap()
        snap.local_targets = targets
        return snap

    a, b = SnapTarget("A", (100, 100, 140, 122)), SnapTarget("B", (100, 122, 140, 144))
    check("resting on a control picks it even when the next one touches it",
          snap_with(a, b).select((120, 119)) == a)
    row, btn = SnapTarget("Row", (0, 100, 400, 140)), SnapTarget("Go", (350, 110, 380, 130))
    check("a button inside a clickable row wins when aimed at", snap_with(row, btn).select((360, 120)) == btn)
    check("and the row wins elsewhere", snap_with(row, btn).select((100, 120)) == row)

    left, right = SnapTarget("L", (100, 100, 130, 120)), SnapTarget("R", (150, 100, 180, 120))
    check("halfway between two controls is undecided", snap_with(left, right).select((140, 110)) is None)
    check("the way the hand is heading decides",
          snap_with(left, right).select((140, 110), (250, 0)) == right
          and snap_with(left, right).select((140, 110), (-250, 0)) == left)
    snap = snap_with(left, right)
    snap.selected = left
    for _ in range(12):
        snap.learn()
    snap.clear()
    check("a control clicked often wins the tie", snap.select((140, 110)) == left)
    check("but never steals an aim that is on another", snap.select((152, 110)) == right)
    check("a fast pass does not grab controls", snap_with(left).select((110, 110), (2000, 0)) is None)

    close = SnapTarget("Close", (100, 100, 114, 114), careful=True)
    check("window buttons need deliberate aim", snap_with(close).select((125, 107)) is None
          and snap_with(close).select((108, 107)) == close)

    path = Path(tempfile.mkdtemp()) / "habits.json"
    habits = ClickHabits(path)
    habits.add(SnapTarget("Secret plan", (0, 0, 50, 20)))
    habits.save()
    check("habits survive a restart", ClickHabits(path).bonus(SnapTarget("Secret plan", (5, 5, 55, 25))) > 0)
    check("without storing any names", "Secret" not in path.read_text())


def test_glide() -> None:
    section("Smooth cursor between camera frames")
    cur = Cursor(dry_run=True)
    sent = []
    cur._post = lambda kind, x, y, *a: sent.append((x, y))
    cur._post_scroll = lambda dx, dy: sent.append(dy)
    cur._start_glide = lambda: None         # step it by hand, touching nothing
    cur.dry_run = False
    cur._pos = cur._shown = (100.0, 100.0)
    cur.glide_to(140.0, 100.0)
    for _ in range(4):
        cur._glide_step(1 / 120)
    xs = [p[0] for p in sent]
    check("one camera frame becomes several small steps",
          len(xs) == 4 and xs == sorted(xs) and max(np.diff([100.0, *xs])) < 20, str(np.round(xs, 1)))
    check("most of the way there within a frame", xs[-1] > 134, f"{xs[-1]:.1f} of 140")
    sent.clear()
    cur.press()
    check("a click lands exactly on the aim, not mid-glide", sent[-1] == (140.0, 100.0))
    cur.release()
    sent.clear()
    cur.scroll(dy=47)
    for _ in range(30):
        cur._glide_step(1 / 120)
    check("a scroll is spread out and none of it is lost", sum(sent) == 47 and len(sent) > 4, str(sent))
    cur.scroll(dy=47)
    cur.scroll(dy=-10)
    check("changing direction drops what was left", cur._scroll_left[1] == -10)
    cur.dry_run = True


def test_misread_frame() -> None:
    section("One misread frame")
    st = Settings()
    cur = Cursor(dry_run=True)
    pc = PointerController(st.pointer, st.gestures, ScreenMapper(st.pointer.region), cur)
    pc.mapper.bounds = (0, 0, 1280, 832)
    cur.location = lambda: (640.0, 400.0)
    t = 0.0

    def at(x):
        nonlocal t
        t += 1 / 30
        pc.update(F.extract(S.pose("point", center=(x, 0.6)), "Right"), t, 1 / 30, snapping=False)
        return cur.position[0]

    for _ in range(20):
        rest = at(0.5)
    spike = at(0.85)
    back = at(0.5)
    check("a one-frame jump does not move the cursor", abs(spike - rest) < 8 and abs(back - rest) < 8,
          f"{spike - rest:.1f}, {back - rest:.1f}")
    for _ in range(12):
        far = at(0.85)
    check("a real move still gets there", far - rest > 250, f"{far - rest:.0f}")


def main() -> int:
    print("AirMouse test suite (no camera, nothing real is touched)")
    for fn in (test_features, test_poses, test_library, test_filters, test_gestures,
               test_sequences, test_pointer, test_snap_click, test_click_reliability, test_partial_release, test_index_only_pointing, test_two_fingers, test_scroll_down_rough_tracking, test_scroll_down_hidden_fingers, test_pointing_glitches, test_scroll_lock, test_prediction, test_glide, test_misread_frame, test_primary_hand, test_arrow_shortcuts, test_swipe, test_wave_hold, test_follow_area, test_zoom, test_own_window, test_signs, test_two_hand_zoom, test_recording, test_mini_window, test_window_grab, test_actions, test_engine):
        fn()
    print("\n" + "=" * 62)
    print(f"{len(PASS)} passed, {len(FAIL)} failed")
    for f in FAIL:
        print("  FAILED:", f)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
