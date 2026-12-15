# AirMouse interaction notes

The December 9, 2026 update adds button snapping, live pinch tuning, and a
separate window grab. The interface uses black, white, and gray. Home, Gestures,
Settings, Help, and the control switch share the top bar. The pinch controls sit
under the camera on Home and are also available under Settings → Click & drag.

## December 14 update

| Problem | Cause | Change |
|---|---|---|
| Thumb–index pinch never clicked | The saved close threshold was 0.15, from a firm-pinch calibration. A normal fingertip touch reads 0.25–0.33, so the pinch never closed. A bent index with the other fingers folded also failed the pose check (curl limit 0.55). | Settings version 6 resets the pinch values to 0.35 / 0.44. `calibrate` asks for a light touch and won't save a close threshold under 0.24. The index pose check allows a curl up to 0.80. A fist reads about 0.98. |
| Pointer too sensitive and the screen edges hard to reach | A 2× relative gain sat on top of the reach mapping, which already maps the region to the full screen. The cursor moved twice as far as the calibration assumed, and the offset drifted. | Absolute mapping, with slow movement scaled to 0.45× (*Fine-aim speed*). Movement above about 1100 pt/s is 1:1 and removes drift, so a quick sweep reaches any edge. A hand past the region keeps pushing the cursor to the edge. |
| Clicking moved the pointer onto another button | The fingertip anchor moves when the finger bends to pinch. | The cursor follows the index knuckle. When a pinch closes, the cursor rewinds 150 ms, to before the fingers moved. |
| Snapping rarely engaged | It attracted only within 14 pt and only recognized button roles. | Attraction is 30 pt, release 46 pt. Links, menu bar items, menu items, Dock items, tabs, text fields and other `AXPress` elements count. AirMouse turns on the accessibility tree of Chromium and Electron apps so their web content can snap. |
| A click sometimes turned into a right-click or a stuck window grip | A middle finger drifting toward the thumb during a held pinch closed a second channel or started a window grip. After a grip, a curled middle near the thumb kept the release wait open. | Only one click pinch can close at a time. A window grip needs both pinches within 0.25 s. A curled middle finger counts as released. |

## Input behavior

| Interaction | Implementation and recovery |
|---|---|
| Pointing and snapping | The index knuckle drives the pointer by default. When one nearby target is clear, AirMouse moves the pointer to its center. The default attraction distance is 30 screen points from the target. A selected target holds within 46 points, and a deliberate move away or into a neighboring button can release it. The desktop lookup uses macOS accessibility hit testing. |
| Click | Thumb–index distance closes below the configured close threshold and reopens above the release threshold. Pose eligibility is checked when the pinch begins. A temporary pose change on reopening can still complete a recognized pinch. The pointer is held during a pending pinch so the click lands where the user aimed. |
| Drag and selection | Moving the palm while a thumb–index pinch is held can start a left-button drag. A snapped target requires a stronger, sustained movement before dragging, so fingertip motion while forming the pinch is less likely to start a drag. Lifting the fingers or losing tracking releases the held button. |
| Window grab | Bringing thumb, index, and middle together reserves both pinch channels. After the palm moves, AirMouse checks the original pointer location for an exposed title bar and begins a left-button drag if it finds one. Opening either finger drops the window. Reopen both pinch pairs before starting a new gesture. A failed title-bar lookup sends no mouse press and the grip does not also right-click. |
| Live calibration | The three sliders use shared settings and update the detector immediately. The video overlay shows the raw gap minus the zero point, with a minimum display value of zero. **Live gap** shows the raw distance used by the detector. The zero point affects the preview only. |

A test recording showed approximately **0.25–0.33** at contact and **0.46–0.51**
with the fingers slightly open. The trial calibration used **0.37** to close,
**0.42** to release, and **0.33** as the display zero. Those values describe
that trial. Calibrate against the live readings for the current hand position
and camera angle.

## Troubleshooting

| What you see | What to check |
|---|---|
| The hand skeleton moves but no click lands | **Take control** means the app is still Watching. Use the trackpad to enable control. |
| **Live gap** falls but **Pinch held** never appears | Compare the raw reading with **Close below**. The finger must also pass the pose check. |
| **Pinch held** appears and never clears | Open the fingers until the raw gap goes above **Release above**. |
| **Dragging** appears during a tap | Check **Move to start a drag** and **Or hold still for** under Click & drag. |
| **Aim at a title bar** appears after a three-fingertip grip | Try a clear part of a standard macOS title bar, away from its buttons. |
| An app's button does not snap | Desktop snapping depends on the button being exposed to macOS accessibility and on AirMouse holding Accessibility permission. |

## Verification

The automated suite passed **82 checks**. It uses synthetic landmarks and dry-run
mouse and keyboard output. Checks cover target ambiguity and escape, holding a
target through a pinch, distinguishing clicks from drags, calibration,
window-grab arbitration, and releasing a held button after tracking loss. Run it
from the project root.

```bash
.venv/bin/python -B tests/test_airmouse.py
```

The desktop UI was checked at 1080 × 760 and 940 × 680. Checks included
navigation across the four main pages, every settings section, gesture dialogs,
and the control state. The updated Home screen was also verified after a local
relaunch with the live camera feed. A live left click was reported working
during tuning. A live window move, a Copy-button click in another app, and
repeatable fingertip precision at three meters still need validation.

## Three-meter test plan

The goal is to distinguish all five visible fingertips and reliably detect a
click at three meters. Measure finger identity, location, and gesture success
independently. A model can label all five fingertips while remaining uncertain
about whether a thumb and index finger touch. A single camera can also lose
direct sight of a fingertip behind another finger.

- Start with the present camera at native capture resolution. Hold a ruler in
  the same plane as the hand and count pixels per 10 cm. Record open hands,
  contact, and near misses at 1, 2, 3, and 3.5 m.
- Compare a native-resolution hand crop, brighter even light, and tighter
  optical framing. Include hand motion and wrist angles. Upscaling a crop
  preserves the camera's original detail limit.
- Score all five visible identities together and report error by fingertip.
  Report missed and false clicks separately. Include small targets and
  tracking loss during a held mouse button.

At three meters, an illustrative 1080p camera with a 70° horizontal field of
view captures a 16 mm finger at about seven pixels across. A wide 4K image, or
1080p with genuinely narrower optics, roughly doubles that sampling in the
earlier estimates. These are geometric estimates. The camera, pose, light, and
motion determine measured performance. [MediaPipe hand landmarks](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)

## Source map

| Area | Source |
|---|---|
| Gesture state, click, drag, and release | [Engine](../airmouse/engine/engine.py), [pinch detector](../airmouse/engine/gestures.py) |
| Pointer filtering and screen mapping | [Pointer](../airmouse/engine/pointer.py), [screen mapper](../airmouse/control/screen.py) |
| Button and title-bar lookup | [Desktop targets](../airmouse/control/targets.py) |
| Shared settings and calibration | [Configuration](../airmouse/config.py), [CLI](../airmouse/cli.py) |
| Navigation, camera controls, and styling | [Window](../airmouse/ui/app.py), [pages](../airmouse/ui/pages.py), [theme](../airmouse/ui/theme.py) |
