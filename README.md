# GazeMate v3.1

**Low-cost embodied AI · Active vision · World models · Reinforcement learning · ROS 2**

**▶ [Dream Lab: watch the robots learn, live in your browser](https://nisaral.github.io/GazeMate/sim/)** · [benchmark scores](https://nisaral.github.io/GazeMate/sim/#v2Card)

GazeMate is a ~₹2,500 **two-legged desk walker**. It has 4 SG90 servos (2 from the Electrobot
EB-KIT-085 kit, 2 bought): a hip that twists each leg and an ankle that tilts the robot onto one
foot. A camera head is made from the kit's ESP32-CAM and bracket. An IMU and a distance sensor
watch balance and the table edge. All of it runs on one PCA9685 I²C bus, split on a mini
breadboard, so it can be built **without soldering**. The brain runs on a laptop using computer
vision, RL, a learned world model and ROS 2. Plan, feasibility, parts and wiring:
[`docs/biped_plan.md`](docs/biped_plan.md).

**What it learns first:** to walk on two wobbly ₹70 servos without tipping over, and to stop
*before* the table ends. The world model sees the edge in the camera image and predicts the fall,
instead of waiting for the last-moment distance-sensor reflex.

> **Research question:** Can a world model learned from camera + IMU data teach a ₹2,500
> servo biped to walk and to anticipate table edges, compared with a scripted oscillator gait and
> model-free RL (PPO)? DayDreamer showed world-model walking on an expensive robot dog; this
> project tests it on hobby servos.

## See it
- **Dream Lab** (live simulations): https://nisaral.github.io/GazeMate/sim/. Seven realistic worlds replaying real MuJoCo runs on the CAD model: rules vs rules + vision vs PPO vs the world model.
- **World models, explained**: https://nisaral.github.io/GazeMate/learn/. How world models work, the bridge to real robots, and their limits, with an interactive planning demo.
- **3D blueprint**: https://nisaral.github.io/GazeMate/blueprint/

## Build it
- **Interactive 3D blueprint:** open [`docs/blueprint/index.html`](docs/blueprint/index.html) in a browser. It has a 12-step assembly guide, isolate-and-measure in mm, live wiring, add/remove parts with a live parts list, a walking patrol demo (world-model anticipation vs reflex) and the software map.
- **Biped plan (feasibility, parts, soldering, wiring, learning plan, safety):** [`docs/biped_plan.md`](docs/biped_plan.md).
- **Four-legged alternative:** [`docs/walker_quad_plan.md`](docs/walker_quad_plan.md), blueprint [`docs/blueprint/walker-quad-v3.html`](docs/blueprint/walker-quad-v3.html).
- **Step 1, bench-test the kit as the v1 head:** [`docs/build_hardware.md`](docs/build_hardware.md). This proves the camera, servos and Wi-Fi before cutting anything.
- **Software, from zero to policies:** [`docs/build_software.md`](docs/build_software.md). Works without hardware using the mock robot.

The v1 pan-tilt head (find-and-point task, [`docs/task.md`](docs/task.md); blueprint
[`docs/blueprint/head-v1.html`](docs/blueprint/head-v1.html)) is where the PPO and world-model
pipeline is developed and tested.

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

## Quick start

### 1. Flash the firmware
1. Arduino IDE → Boards Manager → install **esp32 by Espressif** (v3.x). Library Manager → install **ESP32Servo**.
2. Copy `firmware/gazemate_esp32cam/secrets.example.h` → `secrets.h` and fill in your Wi-Fi.
3. Board: **AI Thinker ESP32-CAM**. Hold IO0→GND while resetting to enter flash mode, upload, remove the jumper, reset.
4. Serial monitor (115200) prints the IP. Open `http://<ip>/` on your phone → live view + sliders.

### 2. Run the simulator (any OS, no hardware needed)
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

### 3. ROS 2 bridge (Ubuntu 24.04 + ROS 2 Jazzy)
```bash
cd ros2_ws && colcon build && source install/setup.bash
ros2 launch gazemate_bridge gazemate.launch.py robot_ip:=192.168.1.50
ros2 topic pub /gazemate/cmd sensor_msgs/msg/JointState "{name: [pan, tilt], position: [0.3, -0.2]}" --once
```

### 4. No hardware yet? Use the mock robot
```bash
python sim/mock_robot.py                         # same HTTP API as the ESP32, MuJoCo camera
python sim2real/run_policy_http.py --policy ppo --episodes 8      # pixels -> PPO -> servos
python sim2real/find_object.py "find the red ball"               # language -> colour -> policy
python sim2real/calibrate.py --robot http://127.0.0.1:8080       # sysid (run on real robot later)
```

### 5. ROS 2 on Windows/Mac via Docker
```bash
python sim2real/policy_io.py checkpoints/ppo_gazemate_v2.zip     # portable .pt weights
docker build -f docker/Dockerfile -t gazemate-ros .
docker run --rm -it gazemate-ros bash
#   ros2 launch gazemate_bridge gazemate.launch.py robot_ip:=host.docker.internal ctrl_port:=8080 stream_port:=8081 &
#   ros2 run gazemate_bridge policy_node --ros-args -p repo_root:=/GazeMate -p policy:=ppo
```

## Status

- [x] Phase 0 — Design frozen, repo scaffolded
- [ ] Phase 1 — Hardware assembled and tested
- [ ] Phase 2 — Firmware on device
- [ ] Phase 3 — ROS 2 nodes + logging
- [ ] Phase 4 — Perception + PID baseline
- [ ] Phase 5 — MuJoCo digital twin calibrated (biped twin built; PPO walks straighter and faster than the scripted gait in sim. Calibration on real hardware pending)
- [x] Phase 6 — PPO search/tracking in sim (PPO 68% vs PD 44% target-in-view)
- [ ] Phase 7 — World model + imagined planning (v2 retraining; v1 CEM was only 6%)
- [ ] Phase 8 — Evaluation: PID vs PPO vs world model
- [ ] Phase 9 — Extensions: VLA, LLM, voice, dashboard

## Author
Keyush Nisar

## License
MIT
