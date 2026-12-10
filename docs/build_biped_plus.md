# Build guide: Biped+ (v3.2, knee servos)

Biped+ is the v3.1 walker with one extra SG90 halfway down each leg, acting as a knee that bends
forward and back. The knees let the robot crouch, lift its swing foot, and lean into a slope using
the IMU. It costs about ₹150 more and adds about 20 g.

Build the [v3.1 walker](build_walker.md) first, or follow it alongside this page. Everything there
still applies; this page lists only what changes. The numbers match the simulator
(`sim/biped/model.py` with `knees=True`), so the trained brains match your robot.

## 1. Extra parts

| Part | About ₹ | Notes |
|---|---|---|
| 2× SG90 servos | 150 | the knees |
| 2 more ice-cream sticks | 0 | the shins |
| 2 servo extension leads, 10–15 cm (optional) | 40 | the knee wires are longer than the hip wires |

Nothing else changes: the PCA9685 already has free channels, and the 5 V 2 A supply is still enough.
Add a **second 1000 µF capacitor** across 5 V and GND at the PCA9685 if you didn't already: six
servos pull larger current spikes than four.

## 2. Dimensions that change

| What | v3.1 | Biped+ | Why it matters |
|---|---|---|---|
| Hip shaft height above the sole | 5.75 cm | **6.95 cm** | the leg is 1.2 cm longer to fit the knee servo body |
| Knee axis | none | **halfway** between hip and ankle, horizontal, pointing sideways | bends the leg forward and back |
| Total weight | about 150 g | **about 170 g** (169.5 g in the sim) | keep it under 175 g; SG90s are weak |
| Knee range | none | ±46° (±0.8 rad) | the gait uses much less than this |

Everything else (hip spacing 5.2 cm, foot 3.2 × 5.6 cm, ankle axis 1.0 cm, sensor angles) stays the same.

## 3. Wiring: two more channels

| PCA9685 channel | Servo |
|---|---|
| ch0 / ch1 | left hip / right hip |
| ch2 / ch3 | left ankle / right ankle |
| **ch4 / ch5** | **left knee / right knee** |

Same rules as before: servo power goes to the PCA9685's **V+**, and all grounds are connected.

## 4. Build steps

1. **Thigh.** Fix a stick strut to each hip servo horn, pointing down. Cut it so the knee shaft
   ends up halfway between the hip shaft and the ankle axis.
2. **Knee servo.** Glue a knee SG90 to the bottom of the thigh stick, with its shaft **horizontal and
   pointing outward** (left knee shaft to the left, right knee shaft to the right). That way the knee
   bends the leg forward and back, not sideways.
3. **Shin.** Fix a second stick to the knee horn, pointing down to the ankle servo on the foot.
   Leave the horn screws loose until calibration.
4. **Check the height.** Stand the robot with all servos centred. The hip shaft should be about
   **7 cm** above the desk, and the legs straight and vertical.
5. **Wire** the knee servos to ch4 (left) and ch5 (right). Tie the leads along the thigh so they
   don't snag when the knee bends.
6. **Weigh it.** About 170 g. If it's much heavier, trim glue and foam first.

## 5. Firmware

Easiest: open the [browser flasher](https://nisaral.github.io/GazeMate/flash/) and pick **Biped+**, or upload
`gazemate_plus_update.bin` from that page via the robot's Setup → Firmware update. No code edits.

To build it yourself instead, the same sketch, `firmware/gazemate_walker/gazemate_walker.ino`, drives both robots.
Add this line at the very top of the sketch, above every `#include`:

```cpp
#define GM_BIPED_PLUS
```

This switches the firmware to 6 servos, turns on the knee gait (crouch, foot lift, slope lean), and
adds the two knees to the calibration page. The tuned knee values are already in
`firmware/gazemate_walker/gait.h` and match `sim/biped/gait_plus.json`. Upload as in
[build_walker.md](build_walker.md).

## 6. Calibration

1. Open the robot's web page and open **Servo calibration**. It now lists six servos, with
   `knee_L` and `knee_R` last.
2. Centre each knee with the trim buttons until its leg is **straight and vertical**. Then tighten
   the horn screw.
3. Press **Test +** on each knee. The **foot should move forward** (the knee bends forward). If it
   moves backward, press **Flip** for that knee.
4. Calibrate the hips and ankles as in the v3.1 guide.
5. Stand the robot on the desk and press **Calibrate**. At power-up and on Calibrate, the robot reads
   its tilt from the accelerometer and sets its knees to lean into a slope before it takes a step.
   So you can put it down on a tilted board too.

## 7. What to expect

Results in simulation, gait only, 20 runs each (seeds 7000–7019):

| Test | v3.1 | Biped+ |
|---|---|---|
| Tip-overs on a 5–10° slope (up or down) | 3 / 20 | **0 / 20** |
| Tip-overs when pushed | 2 / 20 | **0 / 20** |
| Tip-overs in a room with weak servos | 3 / 20 | **1 / 20** |
| Tip-overs on a narrow plank / a new desk | 0 / 20 | 0 / 20 |
| Flat walking speed | a little faster | a little slower (it crouches) |

**Known limit:** neither robot climbs a slope well. It stays upright, but uphill it covers only
about 5 cm in a run, against about 50 cm downhill. Grippier feet don't help (the sim tried rubber
friction up to 1.2), so this is a gait limit, not slipping.
