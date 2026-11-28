# Biped digital twin (GazeMate v3.1)

A MuJoCo copy of the 4-servo desk biped in [`docs/biped_plan.md`](../../docs/biped_plan.md), with
the same gait engine and reflexes the ESP32 firmware will run.

| File | What |
|---|---|
| `model.py` | Parametric MJCF: 150 g robot, hip-yaw + ankle-roll legs, 3.2 × 5.6 cm feet, desk with real edges, IMU, VL53L0X rangefinder (45° down), OV2640 camera (25° down) |
| `servo.py` | SG90 non-idealities: speed limit, deadband, gear backlash, horn offsets |
| `gait.py` | Gait engine + edge/fall reflexes. **Reference for the firmware**, plain arithmetic, ports line by line |
| `tune_gait.py` | Searches the oscillator gait (signs, phase, amplitudes, period) on randomised robots, writes `gait_params.json` |
| `biped_env.py` | Gymnasium env: tasks `walk` / `edge` / `patrol`, action modes `command` / `gait` / `joint`, domain randomisation, Wi-Fi latency, `from_params()` |
| `check_twin.py` | Acceptance checks: gait speed/drift/tip-overs, turning, tip-over boundary, edge task with reflex / blind / oracle controllers |
| `view_biped.py` | Drive it with the arrow keys in the MuJoCo viewer |

```bash
python sim/biped/view_biped.py                    # arrows to walk/turn, space to stop, R to reset
python sim/biped/view_biped.py --no-reflex        # see why the edge reflex exists
python sim/biped/check_twin.py --n 20 --images    # numbers + docs/img/biped_twin_camera.png
python sim/biped/tune_gait.py                     # re-tune after changing model.py
```

```python
from sim.biped.biped_env import BipedEnv
env = BipedEnv(task="edge", action_mode="command", render_mode="rgb_array")
obs, info = env.reset(seed=0)
obs, r, terminated, truncated, info = env.step([0.5, 0.0])   # walk at half speed
frame = env.render()                                         # what the ESP32-CAM would see
```

## What is modelled, and what is not

| Modelled | Not (yet) |
|---|---|
| SG90 torque limit (0.15 N·m), stiffness, speed, deadband, backlash, offsets | servo heating and voltage sag under load |
| Per-robot randomisation: torso mass, friction, per-servo gain and torque | foam flex and hot-glue compliance |
| Wi-Fi latency 0–200 ms on policy commands | dropped packets |
| IMU and ToF noise, ToF out-of-range on a drop | VL53L0X timing budget, ambient-light effects |
| Edge and fall reflexes, exactly as in `gait.py` | the tether's pull |
| Camera at the real height and tilt, swaying with the body | motion blur, rolling shutter, auto-exposure |

Sim contact on small light feet tends to be optimistic: real speed is likely lower and slip
higher. Calibrate with real measurements through `BipedEnv.from_params()` before trusting the
absolute numbers.
