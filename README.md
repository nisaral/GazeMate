<div align="center">

# GazeMate

### A ₹1,800 two-legged robot that learns to walk, stop at edges and do tasks, with a tiny int8 brain (15-50 KB) running on an ESP32.

[**▶ Play it live in your browser**](https://nisaral.github.io/GazeMate/sim/play/) ·
[Dream Lab](https://nisaral.github.io/GazeMate/sim/) ·
[Build one (no soldering)](docs/hardware_guide.md) ·
[1-click firmware install](https://nisaral.github.io/GazeMate/flash/)

[![tests](https://github.com/nisaral/GazeMate/actions/workflows/tests.yml/badge.svg)](https://github.com/nisaral/GazeMate/actions/workflows/tests.yml) [![firmware](https://github.com/nisaral/GazeMate/actions/workflows/firmware.yml/badge.svg)](https://github.com/nisaral/GazeMate/actions/workflows/firmware.yml) ![MIT](https://img.shields.io/badge/license-MIT-blue) ![MuJoCo](https://img.shields.io/badge/physics-MuJoCo%20%2B%20MJX-orange) ![ESP32](https://img.shields.io/badge/brain-int8%20on%20ESP32-green) ![cost](https://img.shields.io/badge/build%20cost-%E2%82%B91%2C800-brightgreen)

| Walks to the desk edge and stops by itself | Docks, finds objects, follows a tape line |
|---|---|
| ![edge](docs/img/hero_edge.gif) | ![tasks](docs/img/hero_tasks.gif) |

</div>

## Why this exists

Robot learning demos usually need a $10,000+ robot and a GPU on board. GazeMate asks how far you get with **six ₹70 hobby
servos, an ESP32-CAM and a phone charger**: world models, imitation and RL trained in simulation, squeezed into an **int8
network of ~15 KB** that runs on the robot's own microcontroller at 10 Hz. No laptop in the loop.

## What's in the box

| | |
|---|---|
| **Robots** | MK 3.1 (4 servos) and Biped+ (6 servos, knees), ~150-170 g, printable or foam-board frame, [CAD + STL](cad/) |
| **Simulator** | MuJoCo digital twin with an SG90 servo model (torque, slew, gear play), 13 worlds (desks, bed, kitchen counter, stairs, clutter, slopes) |
| **Learning** | world-action model (flow matching) as teacher → DAgger → int8 student; PPO / SAC / TD3 / CrossQ / ARS baselines; benchmark with held-out worlds and bootstrap CIs |
| **Tasks** | walk, stop at edges, patrol, dock, push a box, follow / dodge a ball, find a named object, follow a tape line |
| **On the robot** | gait + reflexes (edge, fall) + brain on the ESP32; camera colour blobs on the second core; phone page with voice commands |
| **Sim ↔ real bridge** | browser flasher, Wi-Fi setup hotspot, self-test, calibration wizard, brains installed over Wi-Fi, run recorder, twin test that fits the simulator to *your* robot |
| **Scale** | GPU physics (MuJoCo MJX) tunes the gait on 2,048 randomised robots at once; training runs on free Kaggle GPUs |
| **In the browser** | [live simulator](https://nisaral.github.io/GazeMate/sim/play/) with the real physics and brains, [real-vs-sim viewer](https://nisaral.github.io/GazeMate/sim/real/), [3D blueprint](https://nisaral.github.io/GazeMate/blueprint/) |

## Results so far (simulation)

| Brain | Size | Score / success | Notes |
|---|---|---|---|
| Best walking brain (world model v6, int8) | 15 KB, 141 µs per step | **85** on the 6-world benchmark (3 training runs: 68-85, mean 75) | the v3 recipe re-run on the current simulator gives mean 62 (44-79); its old 99 was on the early-December simulator. The world model is now ahead of the v3 recipe, but still behind a plain imitation brain (95) |
| Task brain (one network, 4 tasks) | 26 KB | dock 10/20 · push 11/20 · follow 12/20 · dodge 9/20 | expert that reads exact positions: 18 · 20 · 14 · 20 (dodge expert improved since this brain was trained: it was 17) |
| Task brain (one network, 8 tasks) | 52 KB | dock 20 · line 20 · find ball 20 · find box 20 · push 17 · patrol+home 15 · dodge 14 · follow 12 (of 20) | score 136 (int8, 1 training run; earlier recipe: 113 and 100). Camera + 8×8 ToF grid |
| Biped+ walking brain | 15 KB | 73-99 across 3 training runs | knees lean into slopes: 0/20 tip-overs on 5-10° slopes |

**Sensor note:** the brains above use the 8×8 ToF grid (VL53L5CX, about ₹760 extra), which is not in the ₹1,800 parts list.
With the ₹200 single-beam sensor that is in the list (int8, 1 training run each):

| Brain | Score | Detail |
|---|---|---|
| 8 tasks | 126 | dock 20 · line 20 · find ball 20 · find box 20 · patrol+home 19 · push 16 · dodge 10 · follow 5 (of 20) |
| 8 tasks, 160° camera lens (optional, about ₹850) | 143 | dock 20 · line 20 · find ball 20 · find box 20 · patrol+home 20 · push 20 · follow 14 · dodge 10 (of 20). Not yet tried on a real lens |
| 8 tasks, 160° lens + ball speed (firmware 3.5) | 144 | dock 20 · line 20 · find ball 20 · patrol+home 20 · push 20 · find box 19 · **dodge 17** · follow 11 (of 20). Ties the brain above: on 40 fresh seeds per task it scored 285 of 320 against 295. Pick it for dodging |
| 8 tasks, 160° lens, **small** (96 wide) | **146** | dock 20 · line 20 · find ball 20 · find box 20 · patrol+home 20 · push 20 · dodge 16 · follow 12 (of 20). 16 KB and 147 µs per step against 49 KB and 486 µs: a third of the size, same or better score. 1 training run |
| 8 tasks, 160° lens, tiny (64 wide) | 140 | 8.7 KB, 77 µs per step: dock 20 · line 20 · find ball 20 · find box 20 · push 20 · patrol+home 18 · dodge 12 · follow 12 |
| Walking (WAM v3) | 70 | stops at desk edges in only 8 of 20 runs: keep the robot on the floor or add the 8×8 sensor |

Everything above is measured in simulation; the first hardware build is in progress, with the twin test ready to measure the
sim-to-real gap. Honest numbers, repeat runs and held-out worlds are part of the benchmark on purpose.

## Try it

- **30 seconds, no install:** [play the simulator in your browser](https://nisaral.github.io/GazeMate/sim/play/). Drive with W/A/D, shove it with P, load a trained brain.
- **Build one (~₹1,800, no soldering):** [hardware guide](docs/hardware_guide.md) → [flash from the browser](https://nisaral.github.io/GazeMate/flash/) → join the robot's hotspot → install a brain.
- **Train your own:**
  ```bash
  pip install -r requirements.txt
  python sim/biped/view_biped.py                                            # drive the twin
  python sim/biped/mcu/distill.py --grid --sids dock,pushbox,follow,dodge   # a task brain, ~30 min on a laptop
  python tools/make_brains.py                                               # -> .gmb files you can upload to the robot
  ```

## Repository layout

| Path | What |
|---|---|
| [Play the simulator live](https://nisaral.github.io/GazeMate/sim/play/) | **Real MuJoCo physics in your browser**: drive the robot, shove it, load trained brains, 9 worlds |
| [Install the firmware](https://nisaral.github.io/GazeMate/flash/) | **One-click browser flasher**: no Arduino IDE; the robot then sets up its own Wi-Fi hotspot |
| [Real runs vs the twin](https://nisaral.github.io/GazeMate/sim/real/) | Open a run recorded on the robot and compare it with the simulator |
| [`docs/hardware_guide.md`](docs/hardware_guide.md) | **Start here for hardware**: strict no-solder shopping list with search terms, arrival checks, plug-in wiring map, build order |
| [`docs/build_walker.md`](docs/build_walker.md) | **Walker build and setup**: parts, dimensions that match the twin, pin map, flashing, servo calibration, first walk, adding a policy |
| [`docs/build_biped_plus.md`](docs/build_biped_plus.md) | **Biped+ (knee servos) build**: the two extra servos, wiring on ch4-5, the `GM_BIPED_PLUS` firmware switch, knee calibration, sim results |
| [`docs/biped_plan.md`](docs/biped_plan.md) | v3.1 biped: feasibility, kit reuse, buy list, no-solder build, wiring, learning plan |
| [`docs/walker_quad_plan.md`](docs/walker_quad_plan.md) | v3.0 quadruped alternative |
| [`docs/task.md`](docs/task.md) | v1 head: Find-and-Point task and benchmark protocol |
| [`docs/build_hardware.md`](docs/build_hardware.md) / [`build_software.md`](docs/build_software.md) | Build guides |
| [`docs/blueprint/`](docs/blueprint) | Interactive 3D CAD-style blueprint (single HTML file) |
| [`docs/hardware.md`](docs/hardware.md) | Parts list (India prices), power design, wiring, soldering notes |
| [`docs/architecture.md`](docs/architecture.md) | Software stack, compute split (RTX 4050 / Kaggle T4), operating modes |
| [`docs/roadmap.md`](docs/roadmap.md) | 9 phases, deliverables, evaluation protocol |
| [`docs/world_model_plan.md`](docs/world_model_plan.md) | World model as teacher (plan A), world-model tasks for the real robot (plan B), hardware limits |
| [`firmware/gazemate_esp32cam/`](firmware/gazemate_esp32cam) | ESP32-CAM firmware: MJPEG stream, HTTP servo control, interlocked laser |
| [`ros2_ws/src/gazemate_bridge/`](ros2_ws/src/gazemate_bridge) | ROS 2 Jazzy nodes: camera bridge, servo bridge, teleop |
| [`sim/biped/`](sim/biped) | **v3.1 biped twin**: MuJoCo model, SG90 servo model, gait engine + reflexes (firmware reference), Gym tasks walk/edge/patrol, PPO trainer |
| [`sim/`](sim) | MuJoCo pan-tilt (v1 head) digital twin + Gymnasium env for PPO |
| [`world_model/`](world_model) | RSSM world model, CEM planner, Dreamer-style actor-critic (Phase 7) |
| [`perception/`](perception) | Colour detector + language-to-colour parser |
| [`sim2real/`](sim2real) | HTTP policy runner, system identification, portable policy export |
| [`face/`](face) | Animated browser face (replaces an OLED) |

## Quick start (details)

```bash
pip install -r requirements.txt
python sim/biped/view_biped.py                    # drive the biped twin with the arrow keys
python sim/biped/check_twin.py --n 20             # gait, tipping and edge-task checks
python sim/biped/mcu/bench_v2.py                  # score brains on the benchmark (held-out worlds, CIs)
python sim/biped/twin_fit.py --selftest           # the sim-to-real fitting, on a fake robot
python tools/kaggle_jobs.py push --only taskbc-grid   # train on Kaggle GPUs
```

<details><summary>Older v1 pan-tilt head (ESP32-CAM camera head, ROS 2, mock robot)</summary>


#### 1. Flash the firmware
1. Arduino IDE → Boards Manager → install **esp32 by Espressif** (v3.x). Library Manager → install **ESP32Servo**.
2. Copy `firmware/gazemate_esp32cam/secrets.example.h` → `secrets.h` and fill in your Wi-Fi.
3. Board: **AI Thinker ESP32-CAM**. Hold IO0→GND while resetting to enter flash mode, upload, remove the jumper, reset.
4. Serial monitor (115200) prints the IP. Open `http://<ip>/` on your phone → live view + sliders.

#### 2. Run the simulator (any OS, no hardware needed)
```bash
pip install -r requirements.txt
python sim/biped/view_biped.py                    # drive the biped twin with the arrow keys
python sim/biped/check_twin.py --n 20             # gait, tipping and edge-task checks
python sim/biped/train_ppo_biped.py --task walk --mode gait --steps 400000
```
v1 head simulator:
```bash
pip install -r requirements.txt
python sim/view_sim.py           # look at the digital twin
python sim/train_ppo.py --steps 200000   # train a target-centring policy
```

#### 3. ROS 2 bridge (Ubuntu 24.04 + ROS 2 Jazzy)
```bash
cd ros2_ws && colcon build && source install/setup.bash
ros2 launch gazemate_bridge gazemate.launch.py robot_ip:=192.168.1.50
ros2 topic pub /gazemate/cmd sensor_msgs/msg/JointState "{name: [pan, tilt], position: [0.3, -0.2]}" --once
```

#### 4. No hardware yet? Use the mock robot
```bash
python sim/mock_robot.py                         # same HTTP API as the ESP32, MuJoCo camera
python sim2real/run_policy_http.py --policy ppo --episodes 8      # pixels -> PPO -> servos
python sim2real/find_object.py "find the red ball"               # language -> colour -> policy
python sim2real/calibrate.py --robot http://127.0.0.1:8080       # sysid (run on real robot later)
```

#### 5. ROS 2 on Windows/Mac via Docker
```bash
python sim2real/policy_io.py checkpoints/ppo_gazemate_v2.zip     # portable .pt weights
docker build -f docker/Dockerfile -t gazemate-ros .
docker run --rm -it gazemate-ros bash
#   ros2 launch gazemate_bridge gazemate.launch.py robot_ip:=host.docker.internal ctrl_port:=8080 stream_port:=8081 &
#   ros2 run gazemate_bridge policy_node --ros-args -p repo_root:=/GazeMate -p policy:=ppo
```


</details>

## Status

- [x] Digital twin, benchmark (held-out worlds, repeat runs), 29 trained brains
- [x] On-robot firmware: gait, reflexes, brains over Wi-Fi, camera tasks, recorder, twin test (compiles in CI for 5 variants, one without the PCA9685 servo board)
- [x] Moves with no brain (sway, twist, wave, dance) and turn by angle: in simulation 0 tip-overs; 90° turns land within about 2–3° (median), 180° turns within about 6–9°
- [x] Browser: live simulator, flasher, real-vs-sim viewer
- [ ] First hardware build and twin-test calibration
- [ ] Brains re-trained on the calibrated twin, real-robot benchmark
- [ ] Biped+ hardware, more tasks (voice-named objects, mapping a desk)

## Contributing

New here? Start with [CONTRIBUTING.md](CONTRIBUTING.md): a 5-minute setup, where things live, and the two rules that keep
the simulator and the robot in sync. Good starting points:

- [good first issues](https://github.com/nisaral/GazeMate/labels/good%20first%20issue): small, self-contained tasks
- a new world or task for the arena, or a better brain (beat **99** on the walking benchmark in ~30 KB of int8)
- **built one?** File a [build report](https://github.com/nisaral/GazeMate/issues/new?template=build_report.yml) with your
  twin-test log: real data is what this project needs most

Run `pytest tests -q` before opening a pull request. Please follow the [code of conduct](CODE_OF_CONDUCT.md).

## Cite

```bibtex
@misc{gazemate2026,
  author = {Nisar, Keyush},
  title  = {GazeMate: a sub-\$25 biped that learns world-model brains for a microcontroller},
  year   = {2026},
  url    = {https://github.com/nisaral/GazeMate}
}
```

## Author
Keyush Nisar

## License
MIT
