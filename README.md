# GazeMate v1.0

**Low-cost embodied AI · Active vision · World models · Reinforcement learning · ROS 2**

GazeMate is a small desktop robot head: a camera ("eye") on a 2-axis pan/tilt "neck",
controlled by an ESP32-CAM. Its brain runs on a laptop through ROS 2, computer vision,
reinforcement learning and a learned world model. Later it will turn natural-language
instructions ("find my red bottle") into physical camera movements.

> **Research question:** Can learning a predictive world model improve active visual
> perception and target acquisition compared with classical control (PID) and model-free
> RL (PPO)?

## Repository layout

| Path | What |
|---|---|
| [`docs/hardware.md`](docs/hardware.md) | Parts list (India prices), power design, wiring, soldering notes |
| [`docs/architecture.md`](docs/architecture.md) | Software stack, compute split (RTX 4050 / Kaggle T4), operating modes |
| [`docs/roadmap.md`](docs/roadmap.md) | 9 phases, deliverables, evaluation protocol |
| [`firmware/gazemate_esp32cam/`](firmware/gazemate_esp32cam) | ESP32-CAM firmware: MJPEG stream + HTTP servo control |
| [`ros2_ws/src/gazemate_bridge/`](ros2_ws/src/gazemate_bridge) | ROS 2 Jazzy nodes: camera bridge, servo bridge, teleop |
| [`sim/`](sim) | MuJoCo pan-tilt digital twin + Gymnasium env for PPO |
| [`world_model/`](world_model) | Latent dynamics world model (Phase 7) |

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
- [ ] Phase 6 — PPO search/tracking
- [ ] Phase 7 — World model + imagined planning
- [ ] Phase 8 — Evaluation: PID vs PPO vs world model
- [ ] Phase 9 — Extensions: VLA, LLM, voice, dashboard

## Author
Keyush Nisar

## License
MIT
