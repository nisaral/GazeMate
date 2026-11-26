# Software architecture

```
 Voice / text instruction ("find the red bottle")        [Phase 9]
              │
 LLM + vision-language understanding                       [Phase 9]
              │
 Policy: PID | PPO | world-model planner | mini-VLA        [Phases 4,6,7,9]
              │            ▲
              │       World model (predict next latent view) [Phase 7]
              ▼
 ROS 2 Jazzy (laptop): camera_bridge, servo_bridge, logging [Phase 3]
              │  Wi-Fi (HTTP MJPEG + HTTP servo commands)
 ESP32-CAM firmware + 2× servos                              [Phase 2]
```

| Layer | Tech | Responsibility |
|---|---|---|
| Embedded | ESP32, C++ (Arduino) | Camera, servo PWM, Wi-Fi, phone web UI |
| Middleware | ROS 2 Jazzy | Topics, state, rosbag logging |
| Simulation | MuJoCo | Physics + simulated camera |
| RL | Gymnasium, Stable-Baselines3 | PPO policies |
| World model | PyTorch | Latent dynamics, imagined rollouts |
| Planning | CEM / MPC over world model | Action selection |
| Perception | OpenCV, small YOLO | Detection, tracking |
| Agent (ext.) | Small VLM/LLM (local or API) | Instructions, conversation |

The ESP32 does **not** run ROS 2 or ML. It exposes:
- `http://<ip>/` — phone control page
- `http://<ip>:81/stream` — MJPEG video
- `http://<ip>/capture` — single JPEG
- `http://<ip>/servo?pan=<deg>&tilt=<deg>` — set angles (0–180), returns JSON state
- `http://<ip>/state` — current angles as JSON

## Compute split

| Machine | Role |
|---|---|
| Laptop (i9-13900H + RTX 4050) | ROS 2, sim, live perception, policy inference, most training |
| Spare i3 laptop (optional) | Dedicated Ubuntu/ROS 2 base station |
| Kaggle T4 ×2 (optional) | Heavier offline training. Upload data → train → download checkpoint. Kaggle can't talk to the robot. |

Two T4s ≠ one 32 GB GPU; multi-GPU needs explicit DDP setup. Not needed for this project's model sizes.

## Operating modes
- **Standalone (laptop off):** firmware boots, joins Wi-Fi, phone browser shows video + sliders.
- **Intelligent (laptop on):** ROS 2 + learned policies drive the head.

Internet is not required for local operation.
