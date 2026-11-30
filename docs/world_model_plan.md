# World models on a small robot: plan A and plan B

**Why this exists.** In the on-robot benchmark, world-model actors (TD-MPC2, JEPA, JEPA-Σ) scored 64–67 int8. The
teacher → student methods scored 95. The reason is not that world models are weak. The chip only gets the world
model's *reflex* half: it has no time to imagine and plan, so the strongest part is thrown away. Also the simulator
is already a perfect world model, so a learned one only adds its own errors there.

So there are two ways to use a world model properly:
- **Plan A:** do the planning off the chip, then copy it into the tiny student.
- **Plan B:** give the world model the jobs it is actually good at (real data, memory, long horizons, the camera).

## Plan A: world model as teacher (running)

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
