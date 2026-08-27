# AirMouse

Control your Mac with your hand in front of the webcam. Everything a mouse does —
move, left/right/middle click, double click, drag, scroll — plus gestures you
record yourself and multi-pose shortcuts that work like keyboard chords.

## Start it

```bash
./airmouse.command
```

First run builds the virtualenv and installs dependencies. After that it opens
the window straight away.

**Launch it from Terminal, not from another app.** macOS attributes Camera and
Accessibility permission to whichever application starts the process. Starting
it from Terminal keeps those grants attached to Terminal, where you expect them.

## Permissions

AirMouse needs two, and asks for nothing else:

| Permission | Why | Where |
|---|---|---|
| **Camera** | To see your hand | System Settings → Privacy & Security → Camera |
| **Accessibility** | To move the cursor and send clicks/keys | System Settings → Privacy & Security → Accessibility |

The **Setup** page shows live status for both, with a button that opens the right
settings pane. Grant them, then **quit and relaunch** — macOS only re-reads these
when a process starts.

Run `./airmouse.command doctor` for the same check in the terminal.

## The default gestures

The cursor follows your hand whenever it is visible. On top of that:

| Gesture | Does |
|---|---|
| Pinch thumb + index | Left click |
| Pinch twice quickly | Double click |
| Pinch, then move your hand | Drag |
| Pinch thumb + middle | Right click |
| Two fingers up, move hand | Scroll (page follows your hand) |
| Fist | Park the cursor so you can reposition your hand |
| Index + pinky up | Precision mode — cursor slows right down |

The fist is worth learning first. It works like lifting a mouse off the desk:
park the cursor, bring your hand back to a comfortable spot, open up, and carry
on from where you left off.

**Tap and drag are told apart by movement, not by time.** Pinching in the air is
much slower than clicking a mouse — a deliberate tap easily runs past half a
second — so a time limit tight enough to catch drags turns ordinary taps into
drags instead. Pinch and release without moving and you get a click, however
long you took. Pinch and move and you get a drag. Both thresholds are on the
Settings page under Gesture timing.

## Recording your own

Two kinds, both on the **Gestures** page.

**Record a gesture** teaches AirMouse a new hand shape. Name it, hold the shape
for a couple of seconds while it collects 40 samples, and it tells you how
steadily you held it — plus a warning if the shape is close to one it already
knows. Then bind it to any action.

**Record a shortcut** binds an ordered run of poses to one action, like a
keyboard chord: *three fingers → shaka* to take a screenshot. Hold each pose for
about half a second. AirMouse refuses a chord that is a prefix of an existing one,
because the shorter one would always fire first.

Either can trigger: any mouse action, a keyboard shortcut, typed text, opening an
app or URL, or a shell command.

## Safety

- **Esc** releases control instantly whenever the window has focus.
- Taking your hand out of view stops the cursor and releases any held button.
- AirMouse never starts armed. You press **Take control** every time.
- Quitting releases everything.

## Settings

The **Settings** page has live sliders for cursor steadiness, smoothing,
precision speed, scroll speed, the active area of the frame, and gesture timing.
Changes apply as you drag and save themselves.

*Active area* is the part of the camera frame mapped to your whole screen. It is
deliberately smaller than the full frame so you never have to reach out of view.
Widen it if the cursor feels twitchy; narrow it if you are stretching to reach
the screen edges.

## Terminal use

```bash
./airmouse.command doctor          # permission + model check
./airmouse.command list            # show gestures and their actions
./airmouse.command run --headless  # no window, status line in the terminal
./airmouse.command run --dry-run   # log actions instead of performing them
./airmouse.command reset all       # back to defaults
```

`--dry-run` is the way to try gesture recognition before granting Accessibility:
it prints what it *would* do and never touches your cursor.

## How it works

```
webcam ─→ MediaPipe hand landmarks (21 points)
       ─→ canonical frame   normalise out rotation, scale, position, handedness
       ─→ pose              rule-based shapes + k-NN over your recordings
       ─→ gesture events    debounced poses, pinch tap/hold, pose chords
       ─→ actions           cursor, keyboard, apps, shell
```

Two details carry most of the feel:

**The cursor is filtered in screen pixels, not camera units.** Landmark jitter is
amplified about 3000x on its way to the screen, and the One Euro filter's
speed-adaptive term only does useful work when it sees pixel-scale velocities.

**A velocity-adaptive deadzone sits after the filter.** It is wide while you are
aiming and shrinks to nearly nothing once you are travelling, which is what makes
the cursor hold perfectly still at rest without paying for it in lag. Measured:
0px shake at rest, ~13ms lag while moving.

## Where your data lives

`~/.airmouse/` — `config.json`, `poses.json`, `bindings.json`, and the model.
Set `AIRMOUSE_HOME` to move it.

## Note on mediapipe

Pinned to `0.10.35`. Version 1.0.x crashes on macOS with
`DrishtiMetalHelper ... Service is unavailable` on every detection, for both CPU
and GPU delegates, in all running modes.
