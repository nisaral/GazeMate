"""Shared pieces for the on-robot (ESP32) policy track.

Everything here uses only what the chip has: obs_mode="mcu" (IMU, gyro heading, distance sensor(s), gait state,
servo targets, the commanded mode) and action_mode="residual" (corrections on top of the tuned gait; zero = plain gait).

    SCENARIOS        the benchmark scenarios a no-laptop robot must handle (find-the-mug needs the camera: excluded)
    make_env(...)    one scenario as a BipedEnv in on-robot mode, single beam or VL53L5CX 8x8 grid
    MixEnv           gym env that samples a scenario every episode (for multi-task training)
    oracle_residual  the privileged teacher's (v, w) converted to residual actions (for distillation / DAgger)
    evaluate(...)    run any actor callable obs -> action on held-out seeds and summarise like the Dream Lab benchmark
"""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import benchmark as B  # noqa: E402
import controllers as C  # noqa: E402
from biped_env import BipedEnv  # noqa: E402

SCENARIOS = [s for s in B.SCENARIOS if s["id"] != "goto"]
SID = [s["id"] for s in SCENARIOS]


def make_env(sid, grid=False, **kw):
    scn = [s for s in B.SCENARIOS if s["id"] == sid][0]
    if scn.get("episode_s"):
        kw.setdefault("episode_s", scn["episode_s"])
    return BipedEnv(task=scn["task"], world=scn["world"], obs_mode="mcu", action_mode="residual", tof_grid=grid, **kw)


class MixEnv(gym.Env):
    """Samples one scenario per episode. All scenarios share the same observation/action layout."""
    def __init__(self, grid=False, sids=None, seed=0):
        self.sids = list(sids or SID)
        self.envs = {s: make_env(s, grid) for s in self.sids}
        e0 = self.envs[self.sids[0]]
        self.observation_space, self.action_space = e0.observation_space, e0.action_space
        self.rng = np.random.default_rng(seed)
        self.cur = e0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.cur = self.envs[self.sids[self.rng.integers(len(self.sids))]]
        return self.cur.reset(seed=int(self.rng.integers(1 << 30)), options=options)

    def step(self, a):
        return self.cur.step(a)


def oracle_residual(a_cmd, v_cmd=1.0):
    """Teacher command (v, w) -> residual action [speed, turn, tilt, period]."""
    v, w = float(a_cmd[0]), float(a_cmd[1])
    a0 = -1.0 if v <= 0.05 else float(np.clip(v / v_cmd - 1.0, -1.0, 0.0))
    return np.array([a0, float(np.clip(w / 0.6, -1, 1)), 0.0, 0.0], np.float32)


class OracleResidual:
    def __init__(self, task, seed=0):
        self.o = C.Oracle(task, 2, seed)

    def reset(self, info):
        self.o.reset(info)

    def __call__(self, obs, info):
        return oracle_residual(self.o.act(obs, None, info))


def run(env, policy, seed, oracle=None):
    """One episode. policy(obs) -> action. Returns (result dict, [(obs, teacher_action)] if oracle given)."""
    obs, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    if oracle is not None:
        oracle.reset(info)
    pairs, done, ret, steps = [], False, 0.0, 0
    x0, y0, yaw0 = info["x"], info["y"], info["yaw"]
    while not done:
        if oracle is not None:
            pairs.append((obs.copy(), oracle(obs, info)))
        obs, r, term, trunc, info = env.step(policy(obs))
        ret += r
        steps += 1
        done = term or trunc
    dx, dy = info["x"] - x0, info["y"] - y0
    res = dict(seed=seed, ret=ret, t=steps / env.control_hz, outcome=info["outcome"], tipped=info["tipped"], fell=info["fell_off"],
               reflex=info["reflex_events"] > 0, margin=info["toe_to_edge"],
               fwd=dx * np.cos(yaw0) + dy * np.sin(yaw0), side=abs(-dx * np.sin(yaw0) + dy * np.cos(yaw0)),
               dyaw=abs(np.degrees(np.arctan2(np.sin(info["yaw"] - yaw0), np.cos(info["yaw"] - yaw0)))),
               coverage=len(env.visited) * 0.0025, step_h=info["step_h"], target=info["target_dist"], warned=info["warning"])
    return res, pairs


def evaluate(policy, grid=False, n=20, seed0=5000, sids=None):
    """Same seeds and summary as the Dream Lab benchmark. Returns {sid: summary}."""
    out = {}
    for sid in (sids or SID):
        scn = [s for s in B.SCENARIOS if s["id"] == sid][0]
        env = make_env(sid, grid)
        rows = [run(env, policy, seed0 + k)[0] for k in range(n)]
        out[sid] = B.summarize(scn, rows)
    return out


def score(summary):
    """One number for model selection: successes minus falls and tip-overs, over all scenarios."""
    return sum(v["success"] - 2 * v["falls"] - v["tips"] for v in summary.values())
