# Build guide: software

Everything except step 1 works **without the hardware**. The mock robot serves the exact same
HTTP API as the ESP32, using a MuJoCo camera instead, so you can develop and test the whole stack
before the parts arrive.

```
ESP32-CAM ──Wi-Fi──► laptop: detector → observation → policy (PD / PPO / world model) ──► /servo
   ▲  :81 /stream (MJPEG)                                                        │
   └──────────────────────────── :80 /servo?pan=&tilt=&laser= ◄──────────────────┘
```
Interactive map of how each script connects to each part: [`docs/blueprint/index.html`](blueprint/index.html).

## 0. Set up Python (Windows, macOS or Linux)
```bash
git clone https://github.com/<you>/GazeMate.git && cd GazeMate
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt   # mujoco, gymnasium, stable-baselines3, torch (CPU), opencv
```
A laptop without a GPU is fine for everything here. Use Google Colab for the heavy training
runs (see section 6).

## 1. Flash the firmware
1. Arduino IDE → Boards Manager → **esp32 by Espressif** (v3.x). Library Manager → **ESP32Servo**.
2. Copy `firmware/gazemate_esp32cam/secrets.example.h` to `secrets.h` and enter your Wi-Fi name and password. `secrets.h` is git-ignored.
3. Board **AI Thinker ESP32-CAM**, Partition **Huge APP**. Wire the CP2102 and put the board in flash mode (IO0 → GND, then reset). Upload.
4. Remove IO0 → GND, press reset, and open the serial monitor at 115200. It prints `GazeMate ready: http://<ip>/`.
5. On your phone, open `http://<ip>/` to see the live view and sliders.

HTTP API (the same on the real robot and the mock):

| Endpoint | Does |
|---|---|
| `GET /servo?pan=0..180&tilt=30..150&laser=0/1` | move the head, switch the laser (interlocked, 2 s auto-off) |
| `GET /state` | `{"pan":90,"tilt":90,"laser":0,"ms":...}` |
| `GET /capture` | one JPEG |
| `GET :81/stream` | MJPEG stream |
| `GET /reset?seed=N` | **mock only**: new randomised scene |

## 2. Simulator and the digital twin
```bash
python sim/view_sim.py                 # open the MuJoCo twin (furnished room, red target)
python sim/pid_baseline.py             # classical PD sweep-and-centre baseline
python sim/train_ppo.py --steps 1000000 --n-envs 8 --out checkpoints/ppo_gazemate_v2
```
`sim/gazemate_env.py` models what makes real robots hard: Wi-Fi latency (1–4 control steps),
servo speed limits, observation noise and a difficulty curriculum. After you calibrate the real
robot (step 5), `GazeMateEnv.from_params("sim2real/robot_params.json")` makes the sim match
your hardware.

## 3. Mock robot and the pixel-to-motor loop (no hardware)
```bash
python sim/mock_robot.py                                    # terminal 1: fake ESP32 on :8080/:8081
python sim2real/run_policy_http.py --policy ppo --episodes 8    # terminal 2: pixels → PPO → servos
python sim2real/run_policy_http.py --policy pd  --episodes 8    # compare with the baseline
python sim2real/find_object.py "find the red ball"              # language → colour → policy
python face/face_server.py                                  # optional: animated eyes on :8090
python sim2real/run_policy_http.py --policy ppo --face http://127.0.0.1:8090
```

## 4. ROS 2 (Jazzy)
Native on Ubuntu 24.04:
```bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch gazemate_bridge gazemate.launch.py robot_ip:=<ip>
ros2 run gazemate_bridge policy_node --ros-args -p repo_root:=$PWD/.. -p policy:=ppo
```
On Windows or macOS, use Docker:
```bash
python sim2real/policy_io.py checkpoints/ppo_gazemate_v2.zip   # export portable .pt weights
docker build -f docker/Dockerfile -t gazemate-ros .
docker run --rm -it gazemate-ros bash
# inside: ros2 launch gazemate_bridge gazemate.launch.py robot_ip:=host.docker.internal ctrl_port:=8080 stream_port:=8081 &
#         ros2 run gazemate_bridge policy_node --ros-args -p repo_root:=/GazeMate -p policy:=ppo
```
Topics: `/gazemate/image`, `/gazemate/joint_states`, `/gazemate/cmd`, `/gazemate/target`.

## 5. On the real robot (sim-to-real)
```bash
python perception/color_detector.py --tune --url http://<ip>:81/stream   # tune HSV for your lighting
python sim2real/calibrate.py --robot http://<ip>                    # latency, servo speed, FOV → robot_params.json
python sim2real/run_policy_http.py --robot http://<ip> --policy ppo --show
```
If the real robot performs much worse than the mock, retrain PPO with the calibrated parameters
(`from_params`). This is the sim-to-real loop.

## 6. World model (Phase 7)
```bash
python world_model/collect.py --episodes 600        # pixel episodes + target labels (slow on CPU: use Colab)
python world_model/train_wm.py --steps 30000        # RSSM; prints an open-loop imagination check at the end
python world_model/plan_cem.py --episodes 20        # plan in imagination with CEM
python world_model/train_actor.py --steps 20000     # Dreamer-style actor-critic trained in imagination
```
**On Colab with the CLI:** `colab new -s wm --gpu T4`, then upload a tarball of
`sim world_model perception checkpoints/ppo_gazemate_v2.zip`, then run the steps above with
`MUJOCO_GL=egl`, then `colab download` the checkpoints and `colab stop -s wm`. In Git Bash on
Windows, set `MSYS_NO_PATHCONV=1` so remote paths aren't rewritten.

## 7. Evaluate
Use the protocol in [task.md](task.md) (find-and-point benchmark, tiers T1–T4) and log every
result in [roadmap.md](roadmap.md#results-log). Report the failures as well.
