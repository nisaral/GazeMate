# GazeMate v3.0: 8-servo desk quadruped

GazeMate becomes a **small four-legged walker** that lives on your study table. It is built from
the Electrobot EB-KIT-085 kit plus about **₹1,270 of extras**. The world model's first job is
the most basic one for a legged robot: **walk, and stop before the table ends**.

> **Alternative design.** The current plan is the cheaper two-legged walker:
> [`biped_plan.md`](biped_plan.md). Four legs is the easier, steadier option if the biped tips too much.

Interactive 3D drawing with assembly guide, measurements, wiring and a patrol demo:
[`blueprint/walker-quad-v3.html`](blueprint/walker-quad-v3.html). Earlier designs are kept in the same folder:
the head ([`head-v1.html`](blueprint/head-v1.html)) and the wheeled rover
([`rover-wheels-v2.html`](blueprint/rover-wheels-v2.html)).

## Why legs, and why a world model
- **Walking is a classic world-model problem.** DayDreamer (Wu et al., CoRL 2022) taught a
  real quadruped to roll over, stand and walk **in about 1 hour of real time** by learning a world
  model and practising inside it. That robot costs lakhs. Doing it on ₹70 SG90 servos is open
  territory: RealAnt, the closest cheap quadruped, used model-free RL on Dynamixel servos.
- **Cheap servos make the model necessary.** SG90s have backlash and wobble, and no two legs are
  identical. A hand-tuned gait drifts sideways and slips. The world model learns how *this*
  robot actually moves from camera, IMU and distance readings.
- **Anticipation vs reflex.** A distance sensor gives a last-moment reflex at the edge. The
  world model sees the edge in the camera image ~30 cm ahead, imagines walking there, predicts
  the fall, and stops early and smoothly. The headline metric is **edge stops with zero reflex
  triggers**.

## Kit parts, reused

| Kit part | New job |
|---|---|
| 2× SG90 | the front-left leg (hip + knee) |
| ESP32-CAM | camera head (25° down), Wi-Fi, gait engine, I²C master |
| Pan-tilt U-bracket + plate | fixed neck and head |
| DC screw terminal | power hub |
| CP2102 | flashing |
| 5 V 1 A adapter | bench tests only (too weak for 8 servos) |

## Buy list (≈ ₹1,270 at typical late-2026 Indian prices)

| Part | ₹ |
|---|---|
| 6× SG90 servos (the other 3 legs) | ~360–540 |
| PCA9685 16-channel PWM board | ~220–350 |
| VL53L0X distance sensor (edge reflex) | ~200 |
| MPU6050 IMU (tilt, fall reflex, world-model input) | ~150 |
| Jumper wire pack | ~80 |
| Foam board, ice-cream sticks, hot glue, rubber caps | ~60 |
| 2 m thin 2-core wire (tether) | ~50 |
| 2× 1000 µF ≥10 V capacitors | ~30 |

- **Power:** a **phone charger you own (5 V, 2 A+)** through the tether. The creep gait moves one leg at a time, which keeps peak current around 1 A.
- **Why tethered:** while learning, the robot falls and restarts a lot. A tether means no battery weight and no charging breaks.
- **Cheapest version (about ₹1,120):** skip the IMU. Note that the world model then loses its balance signal.

**Upgrades later** (same bus):
- 2× 18650 cells + 5 V 3 A buck to go untethered (~₹450)
- Neck servo (~₹70)
- 1 mW laser (~₹90)
- An old phone as an overhead camera (₹0). It measures speed, drift and edge distance automatically, which serves as the training reward.

## Why these sensors
- **Edge: VL53L0X, not IR.** The body sits ~7.5 cm high, and TCRT5000 IR sensors only work within ~2 cm. The VL53L0X looks 45° down, sees the desk ~13 cm ahead, and its reading jumps when the desk ends.
- **IMU: MPU6050.** Tilt and shake are the most informative signal about whether a gait is working. The firmware also uses it to go limp if the robot tips past 35°, which saves the servos.
- Everything shares one I²C bus on GPIO14/15: PCA9685 0x40, MPU6050 0x68, VL53L0X 0x29.

## Wiring

| From | To |
|---|---|
| ESP32 `GPIO14` / `GPIO15` | SCL / SDA on PCA9685, MPU6050, VL53L0X |
| PCA ch0/1, 2/3, 4/5, 6/7 | legs FL, FR, BL, BR (hip, knee) |
| Terminal **+** | PCA9685 `V+`, ESP32 `5V` |
| Terminal **−** | every GND (one common ground) |
| ESP32 `3V3` | MPU6050 and VL53L0X VCC |
| 2× 1000 µF | across the terminal, stripe to − |
| Tether (2 m) | phone charger → terminal |

## How control is split
- **On the robot:** a gait engine turns high-level commands into 8 servo angles. A creep gait (one leg in the air at a time) is the stable default. Two reflexes: the **edge stop** (distance jump → freeze forward gait) and the **fall stop** (tilt > 35° → limp). There is also a 0.5 s dead-man hold.
- **On the laptop:** policies send `/walk?v=&w=` (speed, turn) and later gait parameters (step height, stride) or small per-joint corrections. Starting from high-level commands keeps real-world learning safe and fast. Raw joint control comes after the world model is trustworthy.

## Learning plan
1. **Scripted creep gait (baseline).** It walks, drifts, and only stops at the reflex.
2. **MuJoCo twin** with servo lag, backlash and foot slip, plus a desk with edges. Gym tasks: walk straight, stop before the edge, patrol, walk to an object.
3. **World model** (the RSSM already in `world_model/`) trained on sim + tethered real runs, with frames + IMU + distance + commands. Use **CEM planning** that rejects imagined falls, then the **Dreamer-style actor-critic** that practises inside the model.
4. **Benchmark** (N ≥ 20 runs per controller, same start poses):

| Metric | Definition |
|---|---|
| Straightness | sideways drift per 30 cm walked |
| Speed | cm/s over a 30 cm walk |
| Early stops | % of edge approaches stopped before the reflex triggers |
| Stop margin | distance from the edge when stopped (target 3–6 cm) |
| Falls | must be 0 (tether + reflexes) |
| Real-world practice needed | minutes of tethered data to reach the above |

## Safety
- Always tethered and supervised while learning. Hang the tether so it can never pull the robot off the table.
- Test both reflexes by hand before the first desk walk: hold the robot at the edge (the legs must freeze), then tilt it (it must go limp).
- First walks happen on the **floor**.
