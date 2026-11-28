"""Drive the biped twin by hand in the MuJoCo viewer.

    python sim/biped/view_biped.py                 # edge-task desk, scripted gait + reflexes
    python sim/biped/view_biped.py --no-reflex     # watch it walk off the desk

Keys (click the viewer window first): arrow up/down = walk forward/back, left/right = turn,
space = stop, R = new random start. The terminal prints roll, distance-sensor reading and reflex state.
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from biped_env import BipedEnv  # noqa: E402

UP, DOWN, LEFT, RIGHT, SPACE, KEY_R = 265, 264, 263, 262, 32, 82


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="edge", choices=["walk", "edge", "patrol"])
    ap.add_argument("--no-reflex", action="store_true")
    a = ap.parse_args()
    env = BipedEnv(task=a.task, edge_reflex=not a.no_reflex, episode_s=1e6)
    env.reset(seed=int(time.time()) % 10000)
    cmd = np.zeros(2)
    state = {"reset": False}

    def key(k):
        if k == UP:
            cmd[0] = min(1.0, cmd[0] + 0.5)
        elif k == DOWN:
            cmd[0] = max(-1.0, cmd[0] - 0.5)
        elif k == LEFT:
            cmd[1] = min(1.0, cmd[1] + 0.5)
        elif k == RIGHT:
            cmd[1] = max(-1.0, cmd[1] - 0.5)
        elif k == SPACE:
            cmd[:] = 0
        elif k == KEY_R:
            state["reset"] = True

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = env.torso_id
        v.cam.distance, v.cam.elevation = 0.45, -20
        last_print = 0.0
        while v.is_running():
            t0 = time.time()
            if state["reset"]:
                env.reset(seed=int(time.time()) % 10000)
                cmd[:] = 0
                state["reset"] = False
            obs, r, term, trunc, info = env.step(cmd.copy())
            v.sync()
            if time.time() - last_print > 0.5:
                last_print = time.time()
                print(f"cmd v={cmd[0]:+.1f} w={cmd[1]:+.1f} | roll {np.degrees(info['roll']):+5.1f} deg | "
                      f"tof {obs[5] * 50:4.1f} cm | edge reflex {'ON ' if obs[6] > 0.5 else 'off'} | "
                      f"toe-to-edge {info['toe_to_edge'] * 100:5.1f} cm"
                      + (" | TIPPED (R to reset)" if info["tipped"] else "") + (" | FELL OFF (R)" if info["fell_off"] else ""))
            time.sleep(max(0.0, 1 / env.control_hz - (time.time() - t0)))


if __name__ == "__main__":
    main()
