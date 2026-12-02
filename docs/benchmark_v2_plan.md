# Benchmark v2, a better world model, and the hardware track

Status (Dec 2026): world-action model v3 scores 99/120 on the chip and leads the board. That is exactly the moment the
benchmark stops being useful. The six scenarios are close to saturated, 20 runs per scenario gives roughly ±5 points of
noise, and most of the separation comes from one task (edge). This plan fixes the measuring stick first, then the world
model, while the hardware is brought up in parallel.

## 1. Why the current benchmark is no longer enough

- **Ceiling:** the max is 120 (6 scenarios × 20 runs). The top four brains sit within 99–90, inside the noise.
- **No uncertainty:** one number per brain, no confidence interval. The 94 fp32 → 99 int8 "improvement" of WAM v3 is
  almost certainly noise.
- **Training = testing:** every brain trains on the exact six scenarios it is scored on. Nothing measures whether it
  copes with something new, which is the whole argument for a world model.
- **The world model itself is never scored:** we only score the student it teaches, not how well it predicts.

## 2. New simulator tasks (only sensors the robot has: 8×8 ToF, servos, + a $2 IMU)

Split into a **train set** and a **held-out set** that no brain ever trains on.

| Task | What it tests | Set |
|---|---|---|
| Heading hold / turn to angle | Turning control, odometry from the IMU | train |
| Slope 5–10° up and down | Balance, gait adaptation | train |
| Push recovery (random side shoves) | Robustness, needs the IMU | train |
| Narrow plank (drops on both sides) | Edges left and right, not just ahead | train |
| Dead-end escape (walls on 3 sides) | Turning away, not freezing | train |
| Weak servos (battery sag, −25% torque) | Physics shift | held-out |
| Sensor faults (ToF zones dropping out, noise) | Robustness to bad input | held-out |
| Moving obstacle (rolling ball) | Predicting motion: a world-model task | held-out |
| Patrol and return to start | Memory: remember where it came from | held-out |
| New desk shapes / unseen furniture layouts | Generalisation | held-out |

Camera tasks (find the mug, follow a line) stay for later, once the camera pipeline is on the robot.

Every scenario also gets **domain randomisation** (friction, servo lag, mass, ToF noise), so scores predict the real
robot better.

## 3. Better statistics and "real" benchmarks

- **Scoring:** success rate per task with 95% bootstrap confidence intervals, aggregated with the interquartile mean
  (IQM) and probability-of-improvement from *rliable* (Agarwal et al., NeurIPS 2021), the standard for RL comparisons.
  50 runs per task instead of 20.
- **Two headline numbers:** a train-tasks score and a held-out score. The held-out score is the one that matters.
- **World-model scores:** prediction error at 0.5 / 1 / 1.5 s, *edge foresight* (how early the dream sees the drop),
  and calibration (when it's unsure, is it actually wrong?).
- **Sanity check on a public benchmark:** run our world-model code on 2–3 DeepMind Control Suite tasks (walker-walk,
  cheetah-run, a quadruped) and compare to published DreamerV3 / TD-MPC2 curves. If ours is far below, the
  implementation has a bug; if it matches, our results are trustworthy. Cost: about 2 Kaggle GPU runs.
- **Real-world benchmark:** a fixed physical test course (section 5) that mirrors the sim tasks, scored the same way.
  The **sim-to-real gap** (sim score − real score per brain) becomes a tracked number.

## 4. A better world model (v4)

What v3 can't do, and the fix:

| Weakness | Fix |
|---|---|
| Forgets: once the edge leaves the sensor's view it's gone | **Memory**: a recurrent latent (GRU) or a small transformer over the last few seconds, so "I saw a drop 2 s ago, to my left" is kept |
| One model per sensor setup, trained on 6 tasks | **Multi-task**: one model trained on all train tasks with a task embedding; more varied data → better physics |
| Overconfident in situations it hasn't seen | **Uncertainty**: a small ensemble of 3–5 heads; the student learns to slow down / stop when the heads disagree (safety) |
| Edge stopping still 15/20 on the chip | Stop-decision head trained with the event-replay trick, and the uncertainty stop above |
| 1.5 s horizon | Two levels: a coarse 4 s plan + the fine 1.5 s chunk |
| Sim only | **Real-data fine-tuning**: a residual model trained on the robot's own SD-card logs (plan B1) |

The constraint doesn't change: the big model lives on the laptop / Kaggle; the robot runs a distilled int8 student
(≤ 32 KB flash, ≤ 1 ms per decision on the ESP32-S3). Optional later: laptop-in-the-loop over Wi-Fi so the big
model plans live (plan B2).

## 5. Hardware track (runs in parallel; this is your part)

| Phase | What | Output |
|---|---|---|
| **H0 Bring-up** | Build, calibrate servos, flash gait + reflexes only. Mount the VL53L5CX. Add an MPU-6050 IMU (~$2, shares the I²C bus with the ToF). | Robot walks and stops by reflex |
| **H1 Logger** | Firmware logs every control step (sensors, action, servo commands) to the ESP32-CAM's microSD slot | Real data for the world model |
| **H2 System ID** | Measure servo lag, walking speed, turn rate, fall angle; compare with `check_twin.py` and update the sim | Sim matches the real robot |
| **H3 Test course** | Tape-marked course on your real desk/table/bed/floor mirroring the sim tasks; run gait-only, DAgger, WAM v3, 10 runs each | First real scores + sim-to-real gap |
| **H4 Real fine-tune** | ~30 min of logs → fine-tune world model v4 on laptop → re-distill → reflash | The loop that makes it better on *your* robot |

Hardware notes:
- The ESP32-CAM's SD slot and camera use most GPIOs: keep I²C (ToF + IMU) on two free pins and drive the 4 servos
  from a PCA9685 board on the same I²C bus if pins run out (~$3).
- Servos on their own 5–6 V supply; common ground with the ESP32.
- Shopping list for this plan: MPU-6050, microSD card (8–32 GB), optional PCA9685.

## 6. Order of work

1. **Stats first** (small, cheap): bootstrap CIs, IQM, 50 runs, and re-score the current board. Tells us which gaps are real.
2. **New tasks** in the simulator (train + held-out) with domain randomisation; re-score the top brains.
3. **DMC sanity check** of the world-model code.
4. **World model v4** (memory, multi-task, uncertainty) → distil → score on both sets.
5. Hardware H0–H4 in parallel from now; H3 needs the brains from step 2 onwards, H4 needs v4.

Dream Lab gets a third section: held-out score with error bars, and the sim-vs-real gap once H3 runs.
