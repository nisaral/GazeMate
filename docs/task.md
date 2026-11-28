# The task: Find-and-Point

A robot head that only looks at a red ball is a demo, not a task. Robotics benchmarks score a
system on whether it **completes a defined job, end to end, under a time budget, with a
measurable success criterion**. GazeMate v1.1 does this job:

> **"Point at my keys."** Given an object name, the robot searches the desk, finds the object,
> and holds a laser dot on it. If it saw the object earlier and has since looked away, it should
> go straight back to it instead of searching again.

This needs everything the project is meant to teach: perception (what and where), control (move
the head), RL (a search policy), and a **world model** (memory of things that are out of view
and the ability to imagine where to look). It also ends in a physical action that the robot
checks itself: the camera sees its own laser dot, so pointing error is measured with no human
scoring.

**Hardware cost of the upgrade: about ₹90** (a 1 mW laser module and a 2N2222 transistor). See
[build_hardware.md](build_hardware.md).

## Why it is useful
- **Finding things on a cluttered desk.** "Where's my pen drive?" The robot answers by pointing.
- **Accessibility.** It points out objects for someone with low vision, or acts as a teaching
  pointer ("this is the resistor") on a lab bench.
- **The same skills transfer to other jobs.** Active search plus memory plus visual servoing
  are what auto-framing cameras, inventory scanners and robot arms ("look, then reach") need.
  A second job runs on the same hardware: **auto-framing for video calls and lectures**, which
  keeps a person centred. Commercial versions cost ₹15,000 or more.

## Benchmark protocol (GFP-1)

**Scene:** a desk area about 60 × 40 cm in front of the head with 6–8 everyday objects (cup,
bottle, keys, phone, pen, ball, box), including **2 distractors that share a colour** with a
target.

**Episode:** the head starts at a random pose. The instruction is "point at the <object>".
The budget is 20 s.

**Success:** the laser dot is within **3 cm** of the object's centre and held there for **1 s**.

| Tier | What changes | What it tests |
|---|---|---|
| **T1 Colour** | targets named by colour ("the red ball") | search + servoing (works today) |
| **T2 Open vocabulary** | targets named by type ("the stapler") | detector generalisation (YOLO-World-S on laptop CPU) |
| **T3 Recall** | the robot scans the desk first, then gets queries for objects now out of view | **memory**: does it go straight there? |
| **T4 Moved object** | an object is moved while the head looks away | does memory update, or does it point at stale positions? |

**Metrics per controller** (N ≥ 20 episodes per tier, same seeds and scene layouts):

| Metric | Definition |
|---|---|
| Success rate | % of episodes meeting the success criterion within 20 s |
| Time to point | seconds from instruction to the start of the 1 s hold (successes only) |
| Pointing error | median laser-dot-to-object distance in cm during the hold |
| Search cost | total degrees of pan + tilt travel before success |
| Recall advantage (T3) | time to point on recall queries ÷ time on fresh queries (lower is better) |

**Controllers compared:** PD sweep-and-centre · PPO (reactive, memory obs) · world-model planner
(CEM) · world-model actor-critic (Dreamer-style). The hypothesis is that the world model mainly
wins on **T3/T4**. A reactive policy has no memory of objects it can't currently see.

## Pointing calibration (one-time)
The laser sits about 1.6 cm above the lens, so the dot appears offset from the image centre by an
amount that depends on distance. The laser-offset step in `calibrate.py` (planned) turns the laser
on at a few distances, finds the red dot, and fits the offset as a function of the object's
apparent size. The policy then centres on `target + offset` instead of the image centre.

## Laser safety (non-negotiable)
- Buy a **≤1 mW (class 2)** dot module. Do **not** use 5 mW "KY-008" modules or laser pens.
- The firmware turns the laser **off 2 s** after the last command (a dead-man switch) and
  **refuses** it whenever the head tilts above desk level (`LASER_TILT_LIMIT`).
- Never point it at people, pets, mirrors or windows. Turn it off (`laser=0`) whenever a face
  is detected (planned for the perception stack).

## Status
- [x] Laser endpoint in firmware and mock robot (`/servo?...&laser=1`), with interlocks
- [x] T1 search + tracking policies (PD 44%, PPO 68% target-in-view in sim)
- [ ] Desk scene with multiple objects + laser dot in the MuJoCo twin
- [ ] Laser-offset calibration, pointing-error metric
- [ ] Open-vocabulary detector (T2)
- [ ] World-model memory evaluation (T3/T4)
