# GazeMate v3.1: 4-servo desk biped

GazeMate becomes a **small two-legged walker** for your study table. It is built from the
Electrobot EB-KIT-085 kit plus about **₹1,000 of extras**, and it can be built with **no
soldering**. The world model's first job: **walk on two wobbly legs without tipping over, and
stop before the table ends**.

Interactive 3D drawing with assembly guide, measurements, wiring and a patrol demo:
[`blueprint/index.html`](blueprint/index.html). The four-legged version is kept as an alternative:
[`walker_quad_plan.md`](walker_quad_plan.md) and [`blueprint/walker-quad-v3.html`](blueprint/walker-quad-v3.html).

## Is two legs feasible? Yes, in the right form

There are three ways to build a small biped. Only one fits SG90 servos and this budget.

| Design | Servos | Verdict |
|---|---|---|
| **Shift-and-twist** (hip yaw + ankle roll per leg, big flat feet) | 4 | **Chosen.** Proven by the open-source Otto / Zowi family, thousands built on 4 SG90s at about 11 × 7 × 12 cm. Statically stable: it can stop and stand at any moment. |
| 3 DOF per leg (hip, knee, ankle) | 6 | Possible, but SG90s are near their torque limit at the knee. It walks better but cannot turn or resist sideways pushes without hip roll. Upgrade path only. |
| Dynamic humanoid legs (5–6 DOF per leg) | 10–12 | **Not feasible** on SG90s: too weak, too much backlash. Hobby RL bipeds that walk use smart servos (e.g. 12 × STS3215) and a Jetson. |

### How it walks
1. Both ankle servos tilt the robot ~17° onto the right foot. The left foot lifts ~1.5 cm.
2. Both hip servos twist, so the lifted left foot swings forward.
3. The ankles tilt the other way, putting the weight on the left foot, and the cycle repeats.

The firmware makes this from four oscillators: the ankles follow `sin(φ)` and the hips
`cos(φ)`. Turning comes from twisting the hips asymmetrically. Expect **~1–2 cm/s**.

### Numbers checked
- **Mass:** about 150 g:
  - 4 SG90s: 36 g
  - ESP32-CAM: 12 g
  - Kit bracket and plate: ~20 g
  - PCA9685: 9 g
  - Foam, sticks and feet: ~30 g
  - Wires, breadboard, terminal and capacitors: ~30 g
  - Sensors: 3 g
- **Ankle torque:** the worst case is holding the whole robot over one ankle, with the centre of mass up to one half-track (2.6 cm) away from it. That is 0.15 kg × 2.6 cm ≈ **0.4 kg·cm**. An SG90 gives ~1.5 kg·cm at 5 V, so the margin is about 3.5×. The hips only twist against foot friction.
- **Balance:** the centre of mass sits ~8 cm above the ankles. Getting it over a foot needs atan(2.6 / 8) ≈ 18° of roll, which is within ankle range. Keep heavy parts low and centred.
- **Current:** two ankles holding, one hip moving and Wi-Fi peaks add up to about 1–1.5 A. A 5 V 2 A phone charger is enough. The kit's 1 A adapter is for bench tests only.
- **Edge sensing:** the VL53L0X looks 45° down from 6.6 cm high and sees the desk ~9.5 cm ahead. Body roll changes the beam length by only ~5% (1/cos 17°), so the "desk vanished" jump stays clear.

### What is harder than four legs (be honest about it)
- **Camera sway:** the head rocks ±17° every step. Frames are tagged with the gait phase, and the world model learns the sway (or uses frames from the double-support moment).
- **Tipping over** is now a real failure mode. That is why the fall reflex and the tether hanging from above matter, and it is exactly what the world model should learn to predict.
- **Slower and clumsier turning** than the quadruped.
- **No published work** runs a world model on a ₹70-servo biped. DayDreamer used a costly quadruped; Otto-style robots use hand-tuned oscillators. That makes it a good research gap, but it is a harder first project than the quadruped.

## Kit parts, reused

| Kit part | New job |
|---|---|
| 2× SG90 | the left leg (hip + ankle) |
| ESP32-CAM | camera head (25° down), Wi-Fi, gait engine, I²C master |
| Pan-tilt U-bracket + plate | fixed neck and head |
| DC screw terminal | power input (screw-down, no soldering) |
| CP2102 | flashing |
| 5 V 1 A adapter | bench tests only |

## Buy list (≈ ₹1,000 at typical late-2026 Indian prices)

| Part | ₹ |
|---|---|
| 2× SG90 servos (the right leg) | ~150 |
| PCA9685 16-channel PWM board, **pre-soldered** | ~250 |
| VL53L0X distance sensor (edge reflex) | ~200 |
| MPU6050 IMU, pre-soldered if available | ~150 |
| Jumper wire pack (M-M, M-F, F-F) | ~80 |
| 2 m thin 2-core wire (tether) | ~50 |
| Foam board, ice-cream sticks, hot glue, eraser for foot pads | ~50 |
| Mini breadboard, 170 points | ~40 |
| 2× 1000 µF ≥10 V capacitors | ~30 |

- **Power:** a phone charger you own (5 V, 2 A+) through the tether.
- **Whole robot:** about ₹2,500 including the kit. That is ~₹270 cheaper than the quadruped.

## Does it need soldering?

**No, if you buy the right boards.** The only joints in the whole design are the header pins
on the three small boards, and every one has a no-solder route:

| Board | Usually ships | No-solder option |
|---|---|---|
| PCA9685 | servo headers soldered, 6-pin I²C header sometimes loose | buy a listing marked "soldered" (Robocraze lists one at ~₹249) |
| MPU6050 (GY-521) | header pins loose | pre-soldered listings exist (e.g. Zbotic) |
| VL53L0X | header pins loose on many listings | choose a "soldered" variant, or ask the seller |
| ESP32-CAM | pins soldered | — |

- **Splices:** the I²C bus and the 5 V / GND lines are split on the **mini breadboard** with jumpers, not soldered together.
- **Tether:** it lands in the kit's screw terminal.
- **Capacitors:** their legs push into the breadboard rails.
- **If a board arrives with loose pins:** about 18 joints in total. A ₹250–400 soldering iron does it in 15 minutes. Any local electronics shop will also solder headers for a few rupees.
- **Upgrades:** the optional laser's transistor is the only part that may also need soldering, and it can go on the breadboard instead.

## Wiring

| From | To |
|---|---|
| ESP32 `GPIO14` / `GPIO15` | breadboard SCL / SDA rails → PCA9685, MPU6050, VL53L0X |
| PCA ch0 / ch1 | left / right hip |
| PCA ch2 / ch3 | left / right ankle |
| Terminal + / − | breadboard 5 V / GND rails |
| 5 V rail | PCA9685 `V+`, ESP32 `5V` |
| GND rail | every GND (one common ground) |
| ESP32 `3V3` | 3.3 V rail → MPU6050 and VL53L0X VCC |
| 2× 1000 µF | across the 5 V and GND rails, stripe to − |

I²C addresses: PCA9685 0x40, MPU6050 0x68, VL53L0X 0x29. PCA channels 4–15 are free for a neck,
arms or a laser.

## How control is split
- **On the robot:**
  - A gait engine turns `/walk?v=&w=` into the four oscillators.
  - Reflexes: the **edge stop** (distance jump → stand on both feet) and the **fall stop** (roll > 35° → limp).
  - A 0.5 s dead-man hold that stands still on both feet.
- **On the laptop:**
  - Policies send speed and turn first.
  - Later they send gait parameters (tilt amplitude, hip amplitude, step period), then per-step corrections.
  - The tilt amplitude is the critical one: too little and the foot drags, too much and it tips.

## Learning plan
1. **Scripted oscillator gait (baseline).** Hand-tuned amplitudes. It walks, drifts, sometimes tips, and only stops at the reflex.
2. **MuJoCo biped twin: built**, see [`sim/biped/`](../sim/biped) and the results below. Tasks: `walk` (straight, no tipping), `edge` (stop before the edge), `patrol`. Walking to an object comes later.
3. **World model** (the RSSM already in `world_model/`) trained on frames, IMU roll, distance, gait phase and commands, from sim plus tethered real runs.
   - **CEM planning** rejects imagined tip-overs and imagined walks off the edge.
   - Then the **Dreamer-style actor-critic** practises inside the model.
4. **Benchmark** (N ≥ 20 runs per controller, same start poses):

| Metric | Definition |
|---|---|
| Tip-overs | per metre walked (target 0) |
| Straightness | sideways drift per 30 cm walked |
| Speed | cm/s over a 30 cm walk |
| Early stops | % of edge approaches stopped before the reflex triggers |
| Stop margin | toe-to-edge distance when stopped (target 7–12 cm, i.e. before the reflex zone at ~6.5 cm) |
| Falls off the desk | must be 0 (tether + reflexes) |
| Real-world practice needed | minutes of tethered data to reach the above |

## Digital twin results (sim, 2026-11-28)

The twin ([`sim/biped/`](../sim/biped)):
- **Model:** 150.5 g, hip-yaw + ankle-roll legs, the real foot size, and an IMU, VL53L0X and camera at the real heights and angles.
- **Servo model:** SG90 torque limit, speed, deadband, backlash and trimmed horn offsets.
- **Randomization:** every robot gets a different torso mass, foot friction, and per-servo gain and torque.
- **Timing:** Wi-Fi latency of 0–200 ms on commands. The gait engine and reflexes run in [`gait.py`](../sim/biped/gait.py), which is the reference the firmware will copy.

Reproduce with `python sim/biped/check_twin.py --n 20` and `python sim/biped/train_ppo_biped.py --task walk --mode gait --steps 400000`.

**Gait.** The tuner (`tune_gait.py`) searched servo signs, ankle phase, amplitudes and period on randomized robots. The result: ankles tilt 0.30 rad (17°), hips twist 0.52 rad (30°), 1.0 s period, ankles 90° behind the hips. A foot is in the air ~65% of the time, lifting ~12 mm, with body tilt up to ~12°. Scaling the ankle tilt by 1.5× tips 10/10 robots over, so tipping is real and learnable in the twin.

**Walk straight** (20 held-out randomized robots, 15 s each):

| Controller | Speed | Sideways drift per 30 cm | Heading change | Tip-overs |
|---|---|---|---|---|
| Scripted oscillator gait | 2.66 cm/s | 17.9 cm | 58° | 0/20 |
| **PPO**, `gait` mode, 400k steps (~7 min CPU, not converged) | **4.08 cm/s** | **3.8 cm** | **10°** | 1/20 |

- **Why the scripted gait curves:** a perfect, identical-servo robot walks straight. On randomized robots, each servo difference (gain, backlash, mass, friction, ±1° offsets) adds 10–70° of drift by itself, and together they make some robots walk in circles. That is the cheap-servo problem the learned controllers exist to fix.
- **What PPO used:** gyro-integrated heading (with a realistic bias), IMU roll and the gait phase. With those it learned to correct the drift and stretch the stride.

**Edge task** (20 runs, start 18–40 cm from an edge, heading within ±25°):

| Controller | Falls off | Reflex fired | Stops in the 7–12 cm band |
|---|---|---|---|
| No edge reflex, walk forward | 18/20 | — | 0/20 |
| Edge reflex only (stop when it fires) | 3/20 | 19/20 | 7/20 |
| Oracle (knows the true distance; a stand-in for a perfect world model) | 2/20 | 3/20 | 17/20 |

What the twin taught us about the hardware:
- **The edge reflex must latch and freeze fast.** The ±30° hip twist sweeps the beam sideways, so the raw "no desk" flag flickers. The firmware now latches it, freezes to standing in 0.15 s, and only unlatches after 1 s of turning or backing with the desk in view. These fixes cut reflex-only falls from 5/20 to 3/20.
- **One forward beam only protects head-on approaches.** All remaining falls were oblique crossings, 43–89° away from head-on. Geometrically the beam covers about ±57° of head-on, less during the hip twist. Side approaches need vision, or a second VL53L0X (upgrade below).
- **The camera loses the edge about 11 cm before reaching it** (25° tilt, 48° vertical field of view). Stopping 7–12 cm out therefore means acting on what it saw a moment earlier. That is a memory and prediction job for the world model, not a reactive policy. See [`img/biped_twin_camera.png`](img/biped_twin_camera.png).

Caveat: contact on small, light feet is usually optimistic in simulation, so expect real speeds lower and slip higher. Calibrate through `BipedEnv.from_params()` before trusting absolute numbers.

## Upgrades (same bus, no redesign)
- **Second VL53L0X (~₹200):** angled 30° left/right to cover oblique edge approaches. Two of them need one free GPIO on XSHUT to give the second sensor its own I²C address.
- **Neck servo (ch8, ~₹70):** nods to look further ahead.
- **Two arm servos (ch4/5, ~₹150):** shift weight for balance, and help it stand up after a tip-over.
- **Hip-roll servos (+2, ~₹150):** a 6-servo biped with a cleaner weight shift.
- **2S 18650 pack + buck (~₹450):** untethered. It adds ~100 g, so mount it low under the hips and fine-tune the model afterwards.
- **Old phone as overhead camera (₹0):** automatic speed, drift and edge-distance measurement, which serves as the reward.

## Safety
- Always tethered and supervised while learning. Hang the tether from above, so it can neither pull the robot over nor drag it off the table.
- Before the first desk walk, test both reflexes by hand:
  - Hold the robot at the edge: it must stand still.
  - Tilt it past 35°: it must go limp.
- Tune the tilt on the **floor** first. Only walk on the desk once it can do 20 steps without tipping.

## Prior art
- [Otto DIY](https://hackaday.io/project/11776-otto-diy): open-source 4 × SG90 biped (hip + foot servos, ~11 × 7 × 12 cm, oscillator gait from the Zowi project).
- [DayDreamer](https://danijar.com/project/daydreamer/) (Wu et al., CoRL 2022): world-model learning on real robots, including an A1 quadruped walking in ~1 h.
- [Deep RL for bipedal locomotion: a survey](https://arxiv.org/abs/2404.17070): most real RL bipeds use torque-controlled or smart-servo hardware, not hobby servos.
