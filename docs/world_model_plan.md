# World models on a small robot: plan A and plan B

**Why this exists.** In the on-robot benchmark, world-model actors (TD-MPC2, JEPA, JEPA-Σ) scored 64–67 int8. The
teacher → student methods scored 95. The reason is not that world models are weak. The chip only gets the world
model's *reflex* half: it has no time to imagine and plan, so the strongest part is thrown away. Also the simulator
is already a perfect world model, so a learned one only adds its own errors there.

So there are two ways to use a world model properly:
- **Plan A:** do the planning off the chip, then copy it into the tiny student.
- **Plan B:** give the world model the jobs it is actually good at (real data, memory, long horizons, the camera).

## Plan A: world model as teacher

`sim/biped/mcu/wm_teacher.py`, Kaggle job `wmteacher-grid`.

1. **Learn the world.** Train a TD-MPC2-style latent world model on the robot's own sensors: what comes next, the
   reward, and the chance of falling. The data and training are the same as the TD-MPC2 actor job.
2. **Plan in imagination.** The teacher is MPPI planning inside that model. Every step it imagines 256 action
   sequences 0.8 s ahead, scores each by predicted reward − 10 × predicted fall + long-term value, and refines
   toward the best ones.
3. **Copy into the student.** DAgger, as with the current winner: the 64×64 student drives, the planner labels
   every state the student visits, and the student is retrained. The new data also refines the world model where the
   student actually goes.

Only the student ships: int8, about 8 KB, the same firmware path as `policy_distill_grid.h`.

**How it differs from the current winner.** The DAgger teacher cheats: it reads the true edge distance from the
simulator. This teacher only sees what the robot sees. All of its skill comes from imagination.

**What the result tells us.** The report includes the planner's own score (`teacher_score`, over 10 runs per
scenario instead of 20, so compare it at half scale).

| Result | Meaning |
|---|---|
| Student about 95 or better | Imagination matches a privileged teacher. Use this recipe from now on: it also works on the real robot, where no cheating teacher exists. |
| Planner good, student much worse | The copying step is the bottleneck: more DAgger rounds or a bigger student. |
| Planner itself weak | The world model is the bottleneck: more data or a longer horizon. |

### v1 result (2026-11-30): negative

| | Score | Edge stops |
|---|---|---|
| Planner (teacher itself) | 32 over 10 runs per scenario (about 64 at the usual 20) | 0/10 |
| Student, int8 | 58 | 0/20 |
| Reference: DAgger student | 95 | 19/20 |

The planner walked safely but never stopped at an edge. Cause: the edge task pays its stop bonus only after
standing still for 1.0 s, but the planner looked 0.8 s ahead, so stopping never looked worth it. A stop in the band
was also rare in the data, so the reward and value heads hardly ever saw one.

### v2 (running): the fixes

`wm_teacher.py --name wmteacher2`, Kaggle job `wmteacher2-grid`.
- **Horizon 2 s** instead of 0.8 s, longer than the 1 s stop requirement.
- **Stop plans always considered:** "stop now", "stop after k steps" and "keep walking" are among the imagined
  sequences every step, not left to random sampling.
- **Event replay:** half of each training batch is a window that ends on a success bonus or a fall.
- **Demonstrations in the data:** extra privileged-teacher episodes on edge and step, used only as data. The model,
  the planner and the student still see only the robot's sensors.

### World-action model (running)

`sim/biped/mcu/wam_teacher.py`, Kaggle job `wam-grid`. A different idea from planning: one network **generates the
future and the actions together**. Given what the robot senses now and a "how well should this go" setting, it
imagines the next 1.5 s of sensor readings *and* the actions that produce them, as one sample (flow matching).
- The **world half** forces it to understand consequences: what will I sense if I keep walking?
- The **action half** is read off directly, with no separate planner or value function.
- **Return conditioning** (asking for a top-10 % outcome, with classifier-free guidance) lets it learn from
  mixed-quality data (exploration, falls, demonstrations) and still pick the successful behaviour.

This is the idea behind joint video-action models (UniPi, Decision Diffuser, unified world models), at the scale of
a 41-number sensor vector. It is distilled into the same 8 KB student.

## Other world-model approaches, and where each fits GazeMate

| Approach | Idea | Fits GazeMate how | Cost | When |
|---|---|---|---|---|
| **Residual world model** | Keep MuJoCo, learn only the *difference* between it and the real robot | Best fit for sim-to-real: needs minutes of real data, because the simulator already knows the physics | small | B1 |
| **Learned safety filter** | The world model's fall predictor vetoes risky actions | The fall head is small: it could become a learned reflex on the chip next to the hand-written ones | small | after v2 |
| **Model-based RL boost (MBPO-style)** | Short imagined rollouts as extra training data for RL | Could lift FastTD3 (77) cheaply, using the model we already train | medium | anytime |
| **Real-world Dreamer (DayDreamer)** | Learn the world model and policy directly on the robot | Proven on real legged robots in about an hour; risky with weak SG90s, so use a tether and soft floor | medium | B1/B3 |
| **World model as a test bench** | Score policies inside a model learned from real logs before flashing | Saves real falls and servo wear | small | B1 |
| **Action-conditioned video JEPA (V-JEPA 2-AC style)** | A pretrained video encoder plus a predictor; plan toward a goal image | Camera goals ("go to the mug"); runs on the laptop | large | B4 |
| **Generative video world models (Genie-style)** | Learn a playable simulator from video | Too big for this project; worth reading only | very large | no |

## Plan B: tasks that need a world model (ready, start after the robot walks)

| Step | What | Why a world model | Sim work needed |
|---|---|---|---|
| B1 | **Real-data fine-tuning.** Log 10–20 min of real walking (sensors + actions) to the laptop and fine-tune the world model on it, then rerun plan A's planner-teaches-student loop. | Only real data shows the real servos, weight and grip (the sim-to-real gap). A world model learns from a few minutes; RL needs far more. | Logging endpoint in firmware, loader for real logs |
| B2 | **Laptop-in-the-loop planning.** The chip streams its sensor vector over Wi-Fi at 10 Hz. The laptop plans with the world model and sends back residual commands. The chip keeps its reflexes and falls back to the student if a reply is late. | Gets the full planner on the robot, not just a copy. | `/act` endpoint + watchdog in firmware, laptop planner node |
| B3 | **Long tasks: "patrol and come back", "reach the far corner without nearing an edge twice".** | Needs memory (where the edge was) and planning many seconds ahead, which reflex students lack. Dreamer's GRU memory is the candidate. | New scenarios + rewards in `benchmark.py` |
| B4 | **Camera.** Predict the next camera frame features (JEPA) on the laptop for obstacle and object goals. | Vision is where self-supervised prediction is strongest. | Uses the existing camera stream and detector |

## Hardware: what changes

| | Plan A | B1 | B2 | B3 | B4 |
|---|---|---|---|---|---|
| New parts | none | none | none | none | none |
| Firmware | none (flash the new header) | add data logging | add `/act` + watchdog | none | none |
| Laptop needed while walking | no | while recording | yes | no if distilled | yes |

**The limits we design around:**
- **ESP32 (240 MHz, 320 KB RAM).** An 8 KB student takes well under 1 ms per step, and a 41 KB world-model actor
  also fits. Full planning does not: 256 imagined sequences × 8 steps × 4 refinements is about 100 million
  multiply-adds per step, roughly a second on this chip against a 100 ms budget.
- **On-chip mini-planner (experiment, not promised).** A much smaller world model (hidden size 32) with 32 samples
  and a 4-step horizon is about 1–2 million multiply-adds: maybe 20–40 ms. Try it only if B2's Wi-Fi delay turns
  out to be a problem.
- **Wi-Fi delay.** Typically 20–50 ms on a home network, fine at 10 Hz. The reflexes (edge, fall) always stay on
  the chip, so a late packet never causes a fall.
- **Power.** Unchanged: the 5 V 2 A tether. Wi-Fi streaming adds about 100 mA.
