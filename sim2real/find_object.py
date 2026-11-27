"""Natural-language object search: "find the blue ball" -> colour detector -> trained policy.

The PPO policy was trained only on a red target, but it only ever sees (u, v, visible) from the
detector, so swapping the detector's colour re-targets it without retraining.

Usage:
  python sim2real/find_object.py --robot http://127.0.0.1:8080 "find the blue ball"
  python sim2real/find_object.py --robot http://192.168.1.50 "look at the green cup" --seconds 30
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "perception"))
sys.path.insert(0, str(ROOT / "sim2real"))
from color_detector import ColorDetector  # noqa: E402
from colors import COLORS, parse_instruction  # noqa: E402
from run_policy_http import ObsBuilder, run_episode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instruction")
    ap.add_argument("--robot", default="http://127.0.0.1:8080")
    ap.add_argument("--ppo-path", default=str(ROOT / "checkpoints/ppo_gazemate_v2.zip"))
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--hz", type=float, default=15)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--face", default=None, help="face server URL, e.g. http://127.0.0.1:8090")
    args = ap.parse_args()

    color = parse_instruction(args.instruction)
    if color is None:
        sys.exit(f"No known colour in '{args.instruction}'. Known: {', '.join(COLORS)}")
    print(f"Instruction -> target colour: {color}")

    from stable_baselines3 import PPO
    model = PPO.load(args.ppo_path, device="cpu")
    policy = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731

    s = requests.Session()
    t0 = time.time()
    lat = []
    seen = run_episode(s, args, policy, ColorDetector(COLORS[color]), ObsBuilder(), lat)
    first = next((i for i, v in enumerate(seen) if v), None)
    if first is None:
        print(f"Did not find a {color} object in {args.seconds:.0f}s.")
    else:
        print(f"Found {color} after {first / args.hz:.1f}s; kept it in view "
              f"{np.mean(seen[first:]):.0%} of the time afterwards.")
    print(f"({len(seen)} ticks in {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
