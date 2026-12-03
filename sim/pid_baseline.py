"""Classical baseline for the pan/tilt head: sweep until the target is seen, then PD-centre it.

PDController is the scripted reference policy for GazeMateEnv; world_model/collect.py reuses it to
gather data. Run directly for a 10-episode score.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gazemate_env import GazeMateEnv  # noqa: E402


class PDController:
    def __init__(self, kp=3.0, kd=0.5):
        self.kp, self.kd, self.prev = kp, kd, np.zeros(2)
        self.sweep_dir = 1.0

    def __call__(self, obs):
        u, v, vis, pan = obs[0], obs[1], obs[2], obs[3]
        if not vis:  # search: sweep pan back and forth
            if abs(pan) > 1.4:
                self.sweep_dir = -np.sign(pan)
            return np.array([0.6 * self.sweep_dir, 0.0])
        err = np.array([-u, v])  # pan +left, tilt +up
        out = self.kp * err + self.kd * (err - self.prev)
        self.prev = err
        return np.clip(out, -1, 1)


if __name__ == "__main__":
    env, rets, vis = GazeMateEnv(), [], []
    for ep in range(10):
        obs, _ = env.reset(seed=1000 + ep)
        ctrl, done, ret, seen = PDController(), False, 0.0, []
        while not done:
            obs, r, term, trunc, info = env.step(ctrl(obs))
            ret += r
            seen.append(info["visible"])
            done = term or trunc
        rets.append(ret)
        vis.append(np.mean(seen))
    print(f"PD baseline: return {np.mean(rets):.2f}  target visible {np.mean(vis):.0%}")
