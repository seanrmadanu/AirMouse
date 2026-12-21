# AirMouse

Control your Mac's cursor with a webcam. AirMouse supports pointing, clicking,
selection drags, window moves, scrolling, and custom gestures.

## Start it

```bash
./airmouse.command
```

First run builds the virtualenv and installs dependencies. After that it opens
the window straight away.

Launch from Terminal so Camera and Accessibility permissions are associated with
the launcher you use. AirMouse opens in **Watching** mode. Use your trackpad or
mouse to click **Take control** in the top bar. **Release control** there or
press **Esc** while AirMouse has focus.

## Permissions

AirMouse needs two, and asks for nothing else:

| Permission | Why | Where |
|---|---|---|
| **Camera** | To see your hand | System Settings → Privacy & Security → Camera |
| **Accessibility** | To move the cursor and send clicks/keys | System Settings → Privacy & Security → Accessibility |

**Settings → Permissions** shows the current status and opens the corresponding
macOS settings. Quit and relaunch AirMouse after changing permissions.

Run `./airmouse.command doctor` for the same check in the terminal.

## The default gestures

Your right hand steers; the other hand is ignored, even with both in view. Switch
hands with **Mouse hand** under the camera. Your index finger aims the cursor: tilting it is enough, the palm can stay still. While thumb and index are closing, the
cursor holds still, so a click doesn't drag it onto a neighboring button. The hand
maps onto the screen absolutely: slow movements are scaled down for fine aiming,
and a quick sweep always reaches the screen edges. When the cursor comes within
about 30 points of a button, link, tab or menu item, it snaps to the center and
stays there through the pinch. A click lands where the cursor was just before
your fingers started to close.

| Gesture | Action |
|---|---|
| Touch thumb and index, then open | Left click |
| Repeat a thumb–index pinch quickly | Double click |
| Hold thumb and index together and move your hand | Left-button drag. Start on an empty area of the desktop to draw a selection box. |
| Touch thumb and middle, then open | Right click |
| Aim at an exposed title bar, touch thumb, index, and middle together, then move | Move a window. Open either finger to drop it. |
| Index and middle together, pointing up or down | Scroll up or down. Tilt further to scroll faster. The cursor holds still as soon as the middle finger comes up; spreading the fingers stops the scroll. |
| Make a fist | Park the cursor while you reposition your hand |
| Open hand, swept right to left | Next desktop or full-screen app (Control-→). Pause briefly before swiping again. |
| Open hand, swept left to right | Previous desktop or full-screen app (Control-←) |
| Hold up index and pinky | Slow the cursor for precise movement |

The window grab uses the title bar of a window that macOS exposes. If AirMouse
shows **Aim at a title bar**, move to an empty part of the title bar and try again.
Custom title bars may expose their controls differently.

## Tune your pinch

On **Home**, the three sliders sit directly under the camera. The **Live gap**
readout below them shows the measured thumb–index distance in units of palm
length.

| Slider | Effect |
|---|---|
| **Close below** | Raise the value to accept a wider pinch. |
| **Release above** | Lower the value to release with less finger opening. Keep it above the close threshold. |
| **Gap zero point** | Set it to the measured gap at fingertip contact if you want the number drawn on the video to show zero at contact. This is a display setting. |

The defaults close below **0.35** and release above **0.44**. They come from a
recorded fingertip touch at 0.25–0.33 and a slightly open hand at 0.46–0.51.
`calibrate` won't save a close threshold under 0.24, because a firm-pinch
calibration that low misses ordinary fingertip contact.

Start in **Watching** while you tune. Look at **Live gap** with your fingertips
touching and then slightly open. Set **Close below** above the touching values
and place **Release above** between that threshold and the open-hand values.
Then take control and test a pinch and release on a button.

Adjust **Move to start a drag** in **Settings → Click & drag** when pinch
motion turns into a drag too easily. **Or hold still for** enables timed
dragging when set above zero. A snapped button requires sustained hand
movement to start a drag.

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

Available actions include mouse input, keyboard shortcuts, typed text, opening
an app or URL, and shell commands.

## Safety

- **Esc** releases control instantly whenever the window has focus.
- Taking your hand out of view stops the cursor and releases any held button.
- AirMouse never starts armed. You press **Take control** every time.
- Quitting releases everything.

## Settings

The **Settings** page has live sliders for fine-aim speed, cursor steadiness,
smoothing, precision speed, scroll speed, the active area of the frame, and
gesture timing. Changes apply as you drag and save themselves.

*Fine-aim speed* is how fast the cursor moves for slow hand movements. Lower is
steadier near buttons. Fast movements always follow your hand 1:1, so the whole
screen stays in reach.

*Active area* is the part of the camera frame mapped to your whole screen. It is
deliberately smaller than the full frame so you never have to reach out of view.
**Calibrate reach** fits it to your own comfortable reach in five points. Run it
once after upgrading, since it now follows where your index finger aims.
Widen the area if the cursor feels twitchy. Narrow it if you are stretching to
reach the screen edges.

## Terminal use

```bash
./airmouse.command doctor          # permission + model check
./airmouse.command list            # show gestures and their actions
./airmouse.command run --headless  # no window, status line in the terminal
./airmouse.command run --dry-run   # simulate actions
./airmouse.command diag           # show live pinch readings and detector state
./airmouse.command calibrate      # measure open and pinched readings and save thresholds
./airmouse.command reset settings # restore default settings
```

Use `--dry-run` to simulate input. Pair it with `--headless` for a terminal
status line. The calibration command saves thresholds and a display zero point.
Quit and relaunch the desktop app to load those values.

## How it works

```
webcam ─→ MediaPipe hand landmarks (21 points)
       ─→ canonical frame   normalise out rotation, scale, position, handedness
       ─→ pose              rule-based shapes + k-NN over your recordings
       ─→ gesture events    debounced poses, pinch tap/hold, pose chords
       ─→ actions           cursor, keyboard, apps, shell
```

The One Euro filter and a velocity-adaptive dead zone stabilize the cursor.
AirMouse combines measured fingertip distance, finger pose, and hand movement
to decide when to click, release, or drag. See the
[interaction notes](docs/interaction-notes.md) for design details, verification,
and the three-meter test plan.

## Where your data lives

`~/.airmouse/` contains `config.json`, `poses.json`, `bindings.json`, and the model.
Set `AIRMOUSE_HOME` to move it.

## Note on mediapipe

Pinned to `0.10.35`. Version 1.0.x crashes on macOS with
`DrishtiMetalHelper ... Service is unavailable` on every detection, for both CPU
and GPU delegates, in all running modes.
