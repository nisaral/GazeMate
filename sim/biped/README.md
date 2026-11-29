# Biped digital twin and Dream Lab (GazeMate v3.1)

A MuJoCo copy of the 4-servo desk biped in [`docs/biped_plan.md`](../../docs/biped_plan.md), running in
realistic worlds, with the same gait engine and reflexes the ESP32 firmware will run. Every
benchmark run is exported as a replay for the **Dream Lab** web viewer
([`docs/sim/`](../../docs/sim), served by GitHub Pages), which plays the recorded physics on the CAD model.

| File | What |
|---|---|
| `model.py` | Parametric MJCF: 150 g robot, hip-yaw + ankle-roll legs, 3.2 × 5.6 cm feet, IMU, VL53L0X rangefinder (45° down), OV2640 camera (41° fov, 25° down). SG90 torque–speed curve, torsional foot friction |
| `worlds.py` | Worlds: `desk`, `study_table`, `bed`, `steps`, `rough`, `room`. **Edit the dimensions to match your furniture** |
| `servo.py` | SG90 non-idealities: speed limit, deadband, gear backlash, horn offsets |
| `gait.py` | Gait engine + latched edge reflex + fall reflex. **Reference for the firmware** |
| `tune_gait.py` | Searches the oscillator gait on randomised robots (flat and bumpy), writes `gait_params.json` |
| `biped_env.py` | Gymnasium env: tasks `walk` / `edge` / `step` / `patrol` / `goto`, any world, actions `command` / `gait` / `joint`, camera realism, HSV detector |
| `controllers.py` | Opponents: `scripted`, `rules` (sensor state machine), `rules_vision` (+ classical ground segmentation and colour detection), `ppo` |
| `train_ppo_biped.py` | Trains PPO per task/world |
| `benchmark.py` | Runs every controller on the same seeds in every scenario, writes `docs/sim/data/` (results + replays) |
| `check_twin.py` | Acceptance checks: gait, turning, tip boundary, edge task, `--steps` step-down capability |
| `view_biped.py` | Drive it with the arrow keys in the MuJoCo viewer |

```bash
python sim/biped/view_biped.py --task patrol             # arrows to walk/turn (world: see --help)
python sim/biped/check_twin.py --steps                   # how big a drop can it walk down?
python sim/biped/train_ppo_biped.py --task step --world steps --mode command --steps 300000
python sim/biped/benchmark.py --n 20                     # refresh the Dream Lab data, then git push
```

## Worlds and surfaces

| World | Surfaces (rubber-pad friction) | What it tests |
|---|---|---|
| `desk` | varnished wood 0.65 | edges on all sides |
| `study_table` | wood, laptop 0.40, book 0.55, cloth mouse pad 0.90, cable bump | obstacles, a 2.2 cm book step, a red mug to find, a wall at the back |
| `bed` | cotton sheet 0.50, soft (sinks 4.5 mm), rumpled blanket, soft pillow | soft and uneven ground, 50 cm drop |
| `steps` | wood lanes ending in 0.5–6 cm drops and a cliff | step down, or stop and warn |
| `rough` | 6 mm bumpy mat, cables, erasers | walking straight on uneven ground |
| `room` | tiles 0.40, wood floor 0.60, soft rug 0.95, coir doormat, glass 0.25, yoga mat 1.05, 1 cm threshold | slipping, bumps, a step up, mixed surfaces in one walk |

## What is modelled, and what is not

| Modelled | Not (yet) |
|---|---|
| SG90 stall torque, back-EMF torque–speed drop, stiffness, slew, deadband, backlash, offsets | servo heating, supply sag |
| Per-robot randomisation of mass, friction, per-servo gain and torque | foam and hot-glue flex |
| Sliding and torsional foot friction, soft contact for mattress, rug, pillow | deformable cloth (the blanket is a soft heightfield) |
| Wi-Fi latency 0–200 ms | dropped packets |
| IMU and ToF noise, ToF out-of-range on a drop | VL53L0X timing budget, ambient light |
| Camera at the real lens position, swaying with the body, JPEG artefacts, noise, exposure jitter | motion blur, rolling shutter |
| Edge and fall reflexes exactly as in `gait.py` | the tether's pull, objects being pushed |

Calibrate through `BipedEnv.from_params()` before trusting absolute numbers. Contact on small, light
feet is usually optimistic, so real walking will be slower and slip more.
