# Roadmap

| Phase | Deliverable | Done when |
|---|---|---|
| 1. Hardware | Assembled head, separate servo power | Both servos sweep while streaming, no resets |
| 2. Embedded | `firmware/` flashed | Phone page shows video, sliders move head |
| 3. ROS 2 | `gazemate_bridge` nodes, rosbag logging | `/gazemate/image` + `/gazemate/joint_states` in RViz |
| 4. Perception | Colour/YOLO detector + PID tracker | Centres a moved object within ±10% frame width |
| 5. Simulation | MuJoCo twin, calibrated servo speed + latency | Sim step response matches real within ~20% |
| 6. RL | PPO search + tracking in sim → real | Beats random search; transfers to hardware |
| 7. World model | Latent dynamics + CEM planner | Predicts next view; planner acquires targets |
| 8. Evaluation | PID vs PPO vs world-model planner | Report table below filled |
| 9. Extensions | Mini-VLA, LLM, voice, dashboard | "find the red bottle" works end-to-end |

Phases 1–8 = core project. Phase 9 = stretch.

## Evaluation protocol (Phase 8)
Same targets, same start poses, N ≥ 20 trials per controller, sim and real:

| Metric | PID | PPO | World model |
|---|---|---|---|
| Search success rate | | | |
| Time to acquire (s) | | | |
| Mean tracking error (px) | | | |
| Jerk / smoothness | | | |
| Sim→real performance drop | | | |

## Results log

### 2026-11-26 — Sim, target search + tracking (30 episodes, full difficulty)
| Controller | Return | Target in view |
|---|---|---|
| Random | −53.3 | 8% |
| PD (sweep + centre) | −3.9 | 44% |
| **PPO v2** (1M steps, CPU, curriculum + memory obs) | **66.9** | **68%** |

Fixes that made PPO work: MuJoCo `angle="radian"` (joint limits were ±1.57°), robot self-collisions off,
last-seen-target memory in the observation, difficulty curriculum, angle-error shaping during search.

### 2026-11-27 — ROS 2 stack (Docker, Jazzy) against mock robot, 20 s, same start
| Controller (policy_node) | Rate | Target in view |
|---|---|---|
| PD | 15.1 Hz | 54% |
| **PPO v2** | 15.1 Hz | **98%** |

Pixel → HTTP runner (no ROS), 8 episodes × 10 s: PPO 84%, PD 38%.

### 2026-11-27 — World model (RSSM) + CEM planner, sim, 20 episodes (Colab T4)
300 collected episodes, 15k training steps (val recon ≈ 3–5, reward loss ≈ 0.06).
| Controller | Return | Target in view |
|---|---|---|
| World-model CEM (H=10, N=500) | −47.1 | 6% |

About as good as random search. The model reconstructs frames, but its reward head barely sees a visible target,
because positive-reward frames are rare in the data. Next: recollect in the textured room, use more
PPO-driven episodes so targets are visible, oversample reward>0 sequences, and use a longer planning horizon.

### 2026-11-28 — Biped twin (v3.1), sim, 20 held-out randomised robots
Walk straight, 15 s:
| Controller | Speed | Drift per 30 cm | Heading change | Tip-overs |
|---|---|---|---|---|
| Scripted oscillator gait (tuned in sim) | 2.66 cm/s | 17.9 cm | 58° | 0/20 |
| **PPO** (gait mode, 400k steps, CPU ~7 min) | **4.08 cm/s** | **3.8 cm** | **10°** | 1/20 |

Edge task (stop 7–12 cm from the edge): no reflex 18/20 falls; reflex only 3/20 falls, 7/20 in band;
oracle distance 2/20 falls, 17/20 in band. Remaining reflex falls are all oblique approaches (single beam).
Details: docs/biped_plan.md, "Digital twin results".
