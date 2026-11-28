# GazeMate v2.0: desk rover with a gripper

GazeMate grows from a fixed camera head into a **small desk rover with an arm and a gripper**,
reusing every part of the Electrobot EB-KIT-085 kit plus about **₹900 of extras**.
Interactive 3D drawing with assembly guide, measurements, wiring and a pick-and-place demo:
[`blueprint/index.html`](blueprint/index.html). The original head design is kept at
[`blueprint/head-v1.html`](blueprint/head-v1.html).

## Why this shape
- **The wheels do the turning**, so the arm needs no rotating base. Driving plus one lifting
  joint plus a gripper reaches anything on the desk with only the kit's **two servos**.
- **Eye-in-hand.** The ESP32-CAM rides on the arm, so the gripper is always in view. This makes
  grasping much easier to learn.
- **One expansion bus.** The ESP32-CAM has almost no free pins, so a PCA9685 board drives every
  servo and the motor driver over 2 wires (I²C). Channels 6–15 and the same I²C bus are free for
  future parts.
- **Where the world model earns its place.** Cheap BO motors with no encoders slip and drift,
  and SG90s wobble. Hand-coded kinematics will be off, so a world model that learns *this* robot's
  motion from pixels is the right tool. Pushing and picking objects (how things slide when nudged)
  and staying on the desk (imagining a fall instead of having one) are the other uses.

## Kit parts, reused

| Kit part | New job |
|---|---|
| ESP32-CAM (OV2640) | eye on the arm + Wi-Fi link + I²C master |
| SG90 #1 (was tilt) | **shoulder**: lifts the arm and camera |
| SG90 #2 (was pan) | **gripper** |
| Pan-tilt U-bracket | shoulder mount on the chassis |
| Camera plate | arm root on the shoulder horn |
| DC screw terminal | power hub |
| CP2102 programmer | flashing (unplugged while driving) |
| 5 V 1 A adapter | bench power for testing |

## Buy list (≈ ₹910 at typical late-2026 Indian prices)

| Part | ₹ |
|---|---|
| PCA9685 16-channel PWM board | ~220–350 |
| 2× BO gear motor 300 RPM + 65 mm wheels | ~125–290 |
| DRV8833 dual motor driver | ~60 |
| PCF8574 I/O expander | ~100 |
| 2× TCRT5000 IR edge sensors | ~80 |
| Ball caster | ~40 |
| 1000 µF ≥10 V capacitor | ~15 |
| Jumper wire pack (M-F, F-F) | ~80 |
| USB-A to bare-wire cable (or cut an old one) | ~30 |
| Foam board, ice-cream sticks, hot glue, rubber bands | ~100 |

**Power:** a phone power bank you already own (5 V, 2 A+ port, one that doesn't auto-sleep at
low current). If you need to buy one, add about ₹700.

**Upgrades later** (all plug into the same bus): 3rd SG90 wrist (~₹80), VL53L0X distance
(~₹200), MPU6050 IMU (~₹150), 1 mW laser pointer (~₹90), MG90S metal-gear shoulder (~₹180), and
an old phone as an overhead camera for scoring success (₹0).

## Wiring

| From | To |
|---|---|
| ESP32 `GPIO14` | PCA9685 **SCL** and PCF8574 **SCL** |
| ESP32 `GPIO15` | PCA9685 **SDA** and PCF8574 **SDA** |
| PCA ch0 / ch1 | shoulder servo / gripper servo (signal) |
| PCA ch2–5 | DRV8833 IN1–IN4 |
| DRV8833 OUT A / OUT B | left / right motor |
| TCRT5000 left / right OUT | PCF8574 P0 / P1 |
| Terminal **+** | PCA9685 `V+`, DRV8833 `VM`, ESP32 `5V`, sensor VCC, capacitor + |
| Terminal **−** | every GND (one common ground), capacitor − (stripe) |
| Power bank USB lead | terminal (red +, black −) |

## Safety rules built into the design
- **Edge stop in firmware.** If either edge sensor sees no desk, forward motion is refused.
  This runs on the robot, independent of Wi-Fi and the laptop.
- **Dead-man switch.** The wheels stop if no drive command arrives for 0.5 s.
- First drives happen **on the floor**. Test the edge stop by holding the rover over the edge by hand.

## Build order
1. **Bench-test the kit as the v1 head** ([build_hardware.md](build_hardware.md)). This proves the camera, both servos and Wi-Fi before anything is cut.
2. Build the rover by following the 13-step assembly guide in the [blueprint](blueprint/index.html).
3. Software (next in the repo):
   - Rover firmware: `/drive?l=&r=`, `/arm?shoulder=&grip=`, `/state` with edge flags, dead-man stop.
   - A mock rover with the same API, so all laptop code is testable before the parts arrive.
   - A MuJoCo rover twin (desk, edge, eraser, tray) and a Gym env for pick, push and fetch tasks.
   - A scripted pick-and-place baseline, then PPO, then the world model with CEM and the actor-critic.

## Target tasks (benchmark)
| Task | Success | Why it needs a world model |
|---|---|---|
| **Pick & place**: eraser into tray | object inside the tray within 60 s | sloppy drive + grasp timing |
| **Push to goal**: nudge a cap onto a marked spot | within 2 cm | predicting how pushed objects slide |
| **Fetch**: "bring me the eraser" | dropped within 5 cm of a marker | search + memory of where it was |
| **Stay on the desk**: all tasks | zero edge-stop triggers | imagining the fall instead of having it |

Metrics per controller (scripted, PPO, world model): success rate, time, edge-stop triggers,
and real-world practice needed.
