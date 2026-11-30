# Build guide: the two-legged walker (v3.1)

From parts on the table to a robot that walks and stops at the desk edge by itself, with no laptop
attached. Allow about 3 hours of building and 1 hour of setup. No soldering is needed if you buy
pre-soldered boards. Follow along in the interactive drawing: the [3D blueprint](blueprint/index.html)
has the same steps with the parts highlighted.

The measurements here are the ones the simulator uses (`sim/biped/model.py`). Keeping them makes the
trained policies match your robot.

## 1. Parts

**From the Electrobot kit:** ESP32-CAM, 2× SG90, the pan-tilt U-bracket and plate (neck and head),
the DC screw terminal, and the CP2102 programmer.

**To buy (about ₹1,000):**

| Part | About ₹ | Notes |
|---|---|---|
| 2× SG90 servos | 150 | the right leg |
| PCA9685 16-channel servo board | 250 | buy a "soldered" listing |
| MPU6050 (GY-521) IMU | 150 | pre-soldered if you can find it |
| VL53L0X distance sensor | 200 | pre-soldered variant |
| Jumper wires, M-M / M-F / F-F | 80 | |
| Mini breadboard, 170 points | 40 | |
| 2× 1000 µF capacitors, 10 V or more | 30 | |
| 2 m thin 2-core wire | 50 | the power tether |
| Foam board, ice-cream sticks, hot glue, an eraser | 50 | frame and foot pads |
| Phone charger, 5 V **2 A** or more | 0 | one you own; the kit's 1 A adapter is for bench tests only |

**Optional upgrade: VL53L5CX 8×8 distance sensor (₹800–1,300).** It replaces the VL53L0X, with the
same I²C address and the same pins. In simulation it raised the best policy from 90 to 95, mostly by
seeing edges that are approached at an angle. You can buy it later: the robot works without it.

## 2. Dimensions to keep

| What | Value | Why it matters |
|---|---|---|
| Hip spacing (shaft to shaft) | **5.2 cm** | the width of the weight shift |
| Hip shaft height above the sole | **5.75 cm** | leg length (stick strut about 4.5 cm) |
| Ankle axis height above the sole | **1.0 cm** | how much the body rolls per degree |
| Foot | **3.2 × 5.6 cm** | the support area; bigger is more stable |
| Hip box | 7.6 × 5.4 × 3.4 cm | holds both hip servos shaft-down |
| Distance sensor | front of the hip box, **45° down**, about 6.6 cm above the desk | sees the desk about 10 cm ahead |
| Camera | on the head, 25° down | |
| Total weight | **about 150 g** | the SG90s are weak; every extra 10 g matters |

## 3. Pin map

| From | To |
|---|---|
| ESP32 `GPIO15` | breadboard SDA row → PCA9685 SDA, MPU6050 SDA, VL53L0X SDA |
| ESP32 `GPIO14` | breadboard SCL row → PCA9685 SCL, MPU6050 SCL, VL53L0X SCL |
| ESP32 `3V3` | 3.3 V row → PCA9685 VCC (logic), MPU6050 VCC, VL53L0X VIN |
| Tether + (5 V) | screw terminal → 5 V row → PCA9685 **V+** (servo power) and ESP32 `5V` |
| Tether − | screw terminal → GND row → **every** GND (ESP32, PCA9685, both sensors) |
| 1000 µF capacitor | across the 5 V and GND rows, **stripe to GND** |
| PCA9685 ch0 / ch1 | left hip / right hip |
| PCA9685 ch2 / ch3 | left ankle / right ankle |

I²C addresses: PCA9685 `0x40`, MPU6050 `0x68`, VL53L0X or VL53L5CX `0x29`.

**The two rules that prevent most failures:**
1. Servo power goes to the PCA9685's **V+**, never through the ESP32.
2. **All grounds are connected.** Without a shared ground, the servos twitch at random.

## 4. Build steps

1. **Hip box.** Cut a 7.6 × 5.4 cm bottom plate and top deck from 5 mm foam board. Cut two servo slots
   in the bottom plate, **5.2 cm apart** centre to centre. Push both hip servos in shaft-down and glue
   the back wall between the plates.
2. **Feet.** Glue two ice-cream sticks side by side with a foam layer to make a 3.2 × 5.6 cm foot. Stick
   eraser pieces underneath as rubber pads. Glue an ankle servo flat on top, near the inner edge, with
   its shaft pointing **forward**.
3. **Legs.** A stick strut of about 4.5 cm joins each ankle servo's horn to a hip servo's horn. Don't
   screw the horns down tightly yet: you'll centre them in step 9.
4. **Electronics deck.** Fix the PCA9685, the breadboard and the screw terminal on the top deck. Put
   the MPU6050 flat in the middle, with its arrows lined up with the robot's forward direction.
5. **Head.** Fix the kit bracket and plate on the front of the deck, with the ESP32-CAM tilted 25° down.
6. **Distance sensor.** Fix it under the front of the hip box, angled **45° down**.
7. **Wiring.** Follow the pin map. Plug the servos into PCA9685 ch0–3 in the order shown.
8. **Weigh it.** The target is about 150 g. Trim glue and foam if it's much heavier.

## 5. Software setup

1. **Arduino IDE.** Install the ESP32 board package by Espressif and select "AI Thinker ESP32-CAM".
   Install the library **VL53L0X by Pololu**, or **SparkFun VL53L5CX** for the 8×8 sensor.
2. **Wi-Fi.** Copy `firmware/gazemate_walker/secrets.example.h` to `secrets.h` and enter your Wi-Fi
   name and password. `secrets.h` is never committed.
3. **Flash.** Connect the CP2102 (TX→U0R, RX→U0T, GND, 5V), connect `IO0` to GND, press reset, and
   upload `firmware/gazemate_walker/gazemate_walker.ino`. Then remove the `IO0` wire and press reset
   again.
   Command-line alternative: `arduino-cli compile -b esp32:esp32:esp32cam firmware/gazemate_walker`. Checked with
   ESP32 core 4.0.0: gait only uses 1.05 MB of the 3 MB program space and 52 KB of the 320 KB RAM; with the 8×8 sensor and its
   policy, 1.15 MB and 55 KB.
4. **Open the page.** The serial monitor (115200) prints `GazeMate walker ready: http://<ip>/`. Open that
   address on your phone, on the same Wi-Fi.

## 6. Calibrate the servos (once)

On the robot's page, open **Servo calibration**:

1. **Start** puts all four joints at 0.
2. For each servo, use the −10 / −2 / +2 / +10 µs buttons until the legs are straight and both feet lie
   flat. If a servo is far off (more than about 100 µs), lift its horn and re-seat it one spline over
   instead.
3. Hold the robot in the air and press **Test +** on each servo. The simulator's convention, the same
   for both legs: a hip turns its toe to the **left** (anticlockwise seen from above), and an ankle
   lifts the **left edge** of its foot. If one goes the other way, press **Flip**.
4. Press **Save**. The trims are stored in the ESP32's flash and survive power-off. Then press **Finish**.

## 7. First walk, safely

1. **In the air.** Press Walk: the ankles should rock and the hips should swing. Press Stop.
2. **On the floor**, not the desk yet. Press **Calibrate** (sensors) with the robot standing still,
   then Walk. One foot should clearly lift on each step without tipping over.
3. **Test the reflexes by hand.** Lift the front over an edge: the legs must freeze. Tip the robot past
   35°: the servos must go limp.
4. **On the desk**, in mode Edge-safe, with your hand near the edge.

## 8. Add a learned brain (optional)

Without a policy, the robot runs the tuned gait plus its reflexes. To add a learned policy:

1. Copy a header from `firmware/policies/` to `firmware/gazemate_walker/policy.h`. The current best are
   `policy_distill_grid.h` (8×8 sensor) and `policy_distill_beam.h` (single beam).
2. Uncomment `#define GM_POLICY` at the top of the `.ino`, plus `#define GM_TOF_GRID` if you use the
   8×8 sensor. A policy must match the sensor it was trained with.
3. Flash again. The scores and the full comparison are in the [Dream Lab](https://nisaral.github.io/GazeMate/sim/).

## If something goes wrong

| Symptom | Likely cause |
|---|---|
| Resets when all legs move | brown-out: weak charger, or the capacitor is missing |
| Servos twitch at random | grounds not shared |
| `/state` shows distance 200 cm all the time | the VL53L0X isn't wired, or is aimed at the sky |
| The robot drifts in one direction | the servo trims are off; recalibrate |
| A foot never lifts | ankle tilt too small, or the robot is too heavy; check the weight |
