# GazeMate v2.0

**Low-cost embodied AI · Active vision · World models · Reinforcement learning · ROS 2**

GazeMate is a ~₹2,400 **desk rover with an arm and a gripper**. It is built from the Electrobot
EB-KIT-085 kit (ESP32-CAM, 2× SG90, bracket) plus about ₹900 of extras (BO wheels, a PCA9685
expansion bus, edge sensors). The camera rides on the arm, and the brain runs on a laptop using
computer vision, RL, a learned world model and ROS 2. Plan, parts and wiring:
[`docs/rover_plan.md`](docs/rover_plan.md).

**What it does:** pick-and-place ("put the eraser in the tray"), pushing objects to a goal,
fetching, and never driving off the desk. Cheap motors slip and cheap servos wobble, so the
robot has to *learn* how it really moves. That is the job of the world model.

> **Research question:** Can a world model learned from pixels make sloppy ₹2,400 hardware do
> precise desk tasks, compared with scripted control and model-free RL (PPO)?

## Build it
- **Interactive 3D blueprint:** open [`docs/blueprint/index.html`](docs/blueprint/index.html) in a browser. It has a 13-step assembly guide, isolate-and-measure in mm, live wiring, add/remove parts with a live parts list, a pick-and-place demo with edge-stop, and the software map.
- **Rover plan (parts, wiring, safety, tasks):** [`docs/rover_plan.md`](docs/rover_plan.md).
- **Step 1, bench-test the kit as the v1 head:** [`docs/build_hardware.md`](docs/build_hardware.md). This proves the camera, servos and Wi-Fi before cutting anything.
- **Software, from zero to policies:** [`docs/build_software.md`](docs/build_software.md). Works without hardware using the mock robot.

The v1 pan-tilt head (find-and-point task, [`docs/task.md`](docs/task.md); blueprint
[`docs/blueprint/head-v1.html`](docs/blueprint/head-v1.html)) is where the PPO and world-model
pipeline is developed and tested.

## Repository layout

| Path | What |
|---|---|
| [`docs/rover_plan.md`](docs/rover_plan.md) | v2.0 rover: kit reuse, buy list, wiring, safety, target tasks |
| [`docs/task.md`](docs/task.md) | v1 head: Find-and-Point task and benchmark protocol |
| [`docs/build_hardware.md`](docs/build_hardware.md) / [`build_software.md`](docs/build_software.md) | Build guides |
| [`docs/blueprint/`](docs/blueprint) | Interactive 3D CAD-style blueprint (single HTML file) |
| [`docs/hardware.md`](docs/hardware.md) | Parts list (India prices), power design, wiring, soldering notes |
| [`docs/architecture.md`](docs/architecture.md) | Software stack, compute split (RTX 4050 / Kaggle T4), operating modes |
| [`docs/roadmap.md`](docs/roadmap.md) | 9 phases, deliverables, evaluation protocol |
| [`firmware/gazemate_esp32cam/`](firmware/gazemate_esp32cam) | ESP32-CAM firmware: MJPEG stream, HTTP servo control, interlocked laser |
| [`ros2_ws/src/gazemate_bridge/`](ros2_ws/src/gazemate_bridge) | ROS 2 Jazzy nodes: camera bridge, servo bridge, teleop |
| [`sim/`](sim) | MuJoCo pan-tilt digital twin + Gymnasium env for PPO |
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
- [ ] Phase 5 — MuJoCo digital twin calibrated
- [x] Phase 6 — PPO search/tracking in sim (PPO 68% vs PD 44% target-in-view)
- [ ] Phase 7 — World model + imagined planning (v2 retraining; v1 CEM was only 6%)
- [ ] Phase 8 — Evaluation: PID vs PPO vs world model
- [ ] Phase 9 — Extensions: VLA, LLM, voice, dashboard

## Author
Keyush Nisar

## License
MIT
