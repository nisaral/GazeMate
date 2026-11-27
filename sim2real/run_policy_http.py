"""Drive a GazeMate (mock or real) over HTTP with a trained controller, from camera pixels only.

  camera JPEG -> colour detector -> (u, v, visible) -> same 10-D obs as GazeMateEnv -> policy
  -> delta angles -> /servo?pan=&tilt=

Usage:
  python sim/mock_robot.py &                                  # or a real robot
  python sim2real/run_policy_http.py --robot http://localhost:8080 --policy ppo
  python sim2real/run_policy_http.py --robot http://192.168.1.50 --policy pd --seconds 60
"""
import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "perception"))
from color_detector import ColorDetector  # noqa: E402
from pid_baseline import PDController  # noqa: E402

MAX_STEP = 0.15                     # rad per tick, must match training env
HALF_FOV_V = math.radians(50) / 2   # OV2640 vertical FOV approx (calibrate on hardware)
HALF_FOV_H = math.atan(math.tan(HALF_FOV_V) * 4 / 3)
PAN_LIM, TILT_LIM = (-1.57, 1.57), (math.radians(30 - 90), math.radians(150 - 90))


class ObsBuilder:
    """Rebuilds GazeMateEnv's observation from real measurements."""

    def __init__(self):
        self.prev_action = np.zeros(2)
        self.last_seen = np.zeros(2)
        self.since_seen = 30

    def __call__(self, u, v, vis, pan, tilt):
        if vis:
            self.last_seen = np.array([pan - u * HALF_FOV_H, tilt + v * HALF_FOV_V])
            self.since_seen = 0
        else:
            self.since_seen += 1
        rel = self.last_seen - np.array([pan, tilt])
        return np.array([u, v, vis, pan, tilt, *self.prev_action,
                         rel[0], rel[1], min(self.since_seen / 30, 1.0)], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="http://127.0.0.1:8080")
    ap.add_argument("--policy", choices=["ppo", "pd"], default="ppo")
    ap.add_argument("--ppo-path", default=str(ROOT / "checkpoints/ppo_gazemate_v2.zip"))
    ap.add_argument("--hz", type=float, default=15)
    ap.add_argument("--seconds", type=float, default=10, help="per episode")
    ap.add_argument("--episodes", type=int, default=1, help=">1 uses the mock robot's /reset")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--face", default=None, help="face server URL, e.g. http://127.0.0.1:8090")
    args = ap.parse_args()

    if args.policy == "ppo":
        from stable_baselines3 import PPO
        model = PPO.load(args.ppo_path, device="cpu")
        policy = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731
    else:
        policy = PDController()

    s = requests.Session()
    det = ColorDetector()
    results, lat = [], []
    for ep in range(args.episodes):
        if args.episodes > 1:  # mock robot only: new target placement, same seeds for every policy
            s.get(f"{args.robot}/reset", params={"seed": 1000 + ep}, timeout=3)
        if args.policy == "pd":
            policy = PDController()
        seen = run_episode(s, args, policy, det, ObsBuilder(), lat)
        results.append(np.mean(seen))
        print(f"  episode {ep}: target visible {np.mean(seen):.0%}", flush=True)
    print(f"{args.policy}: target visible {np.mean(results):.0%} over {args.episodes} episode(s), "
          f"loop latency {1000 * np.mean(lat):.0f} ms")


def run_episode(s, args, policy, det, ob, lat):
    st = s.get(f"{args.robot}/state", timeout=2).json()
    cmd = np.radians([st["pan"] - 90, st["tilt"] - 90])
    seen, t_end = [], time.time() + args.seconds
    while time.time() < t_end:
        t0 = time.time()
        jpg = s.get(f"{args.robot}/capture", timeout=2).content
        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        st = s.get(f"{args.robot}/state", timeout=2).json()
        pan, tilt = math.radians(st["pan"] - 90), math.radians(st["tilt"] - 90)
        u, v, vis, _ = det(frame)
        a = np.clip(policy(ob(u, v, vis, pan, tilt)), -1, 1)
        ob.prev_action = a
        cmd = np.array([np.clip(cmd[0] + a[0] * MAX_STEP, *PAN_LIM),
                        np.clip(cmd[1] + a[1] * MAX_STEP, *TILT_LIM)])
        s.get(f"{args.robot}/servo", timeout=2, params={
            "pan": int(round(90 + math.degrees(cmd[0]))),
            "tilt": int(round(90 + math.degrees(cmd[1])))})
        seen.append(vis)
        if getattr(args, 'face', None):
            try:
                s.post(f"{args.face}/update", timeout=0.3,
                       json={'u': u, 'v': v, 'visible': vis, 'mood': 'tracking'})
            except requests.RequestException:
                pass
        lat.append(time.time() - t0)
        if args.show:
            cv2.imshow("GazeMate policy view", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        time.sleep(max(0.0, 1 / args.hz - (time.time() - t0)))
    return seen


if __name__ == "__main__":
    main()
