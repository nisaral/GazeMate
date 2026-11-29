"""Collect a world-model dataset from the biped twin.

Every scenario of the benchmark (benchmark.SCENARIOS), driven by a mix of behaviours so the data
contains good driving, mediocre driving, near-misses, falls and tip-overs (a world model can only
predict what it has seen):
    oracle 35%  privileged teacher (also the demonstrations for the world action model)
    rules_vision 20%, rules 10%, scripted 10%
    explore 25%  random walk/turn commands held 0.5-2 s, biased forward

Per step: frame (64x64 RGB uint8 from the robot camera, with JPEG/noise effects), proprio (the 17
sensor values of the observation), action (v, w), reward, terminal, fail (fell or tipped), and
privileged labels [toe_to_edge, first drop distance, drop height, rise distance, target_dist, target_bearing]
used only as auxiliary training targets and for evaluation.

    python sim/biped/wm/collect.py --episodes 40          # per scenario -> data/wm/<scenario>.npz
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE.parents[2] / "data" / "wm"
BEHAVIOURS = [("oracle", 0.35), ("rules_vision", 0.20), ("rules", 0.10), ("scripted", 0.10), ("explore", 0.25)]
TASKS = ["walk", "edge", "step", "patrol", "goto"]
MAX_STEPS = 300


class Explore:
    name, needs_frame = "explore", False

    def __init__(self, rng):
        self.rng = rng

    def reset(self, info=None):
        self.hold, self.a = 0, np.zeros(2)

    def act(self, obs, frame=None):
        if self.hold <= 0:
            self.a = np.array([self.rng.uniform(-0.3, 1.0), self.rng.uniform(-1, 1) * (self.rng.random() < 0.6)])
            self.hold = int(self.rng.integers(5, 20))
        self.hold -= 1
        return self.a


def labels(info):
    nz = lambda v, d: d if v is None else v
    return [min(info["toe_to_edge"], 0.6), min(nz(info["drop_ahead"], 0.6), 0.6), min(info["drop_h"], 0.2),
            min(nz(info["rise_ahead"], 0.6), 0.6), nz(info["target_dist"], -1.0), nz(info["target_bearing"], 0.0)]


def collect_scenario(args):
    sid, n_eps, seed0 = args
    import controllers as C
    import benchmark as B
    from biped_env import BipedEnv
    scn = [s for s in B.SCENARIOS if s["id"] == sid][0]
    rng = np.random.default_rng(seed0)
    env = BipedEnv(task=scn["task"], world=scn["world"], render_mode="rgb_array", render_size=(64, 64), camera_fx=True,
                   episode_s=MAX_STEPS / 10)
    buf = {k: [] for k in ("frame", "prop", "action", "reward", "terminal", "fail", "label", "episode", "behaviour")}
    names = [b for b, _ in BEHAVIOURS]
    probs = np.array([p for _, p in BEHAVIOURS])
    t0 = time.time()
    for ep in range(n_eps):
        bname = names[rng.choice(len(names), p=probs)]
        ctrl = Explore(rng) if bname == "explore" else C.make(bname, scn["task"], 2, seed=int(rng.integers(1e6)))
        obs, info = env.reset(seed=int(seed0 * 1000 + ep))
        ctrl.reset(info)
        done = False
        while not done:
            frame = env.render()
            if bname == "rules_vision":
                import cv2
                a = ctrl.act(obs, cv2.resize(frame, (160, 120), interpolation=cv2.INTER_LINEAR))
            elif getattr(ctrl, "needs_info", False):
                a = ctrl.act(obs, None, info)
            else:
                a = ctrl.act(obs, None)
            a = np.clip(np.asarray(a, dtype=np.float32)[:2], -1, 1)
            buf["frame"].append(frame)
            buf["prop"].append(obs[:17].astype(np.float32))
            buf["action"].append(a)
            buf["label"].append(np.asarray(labels(info), dtype=np.float32))
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            buf["reward"].append(np.float32(r))
            buf["terminal"].append(bool(term))
            buf["fail"].append(bool(info["fell_off"] or info["tipped"]))
            buf["episode"].append(ep)
            buf["behaviour"].append(names.index(bname))
        if ep % 10 == 9:
            print(f"[{sid}] {ep + 1}/{n_eps} episodes, {len(buf['reward'])} steps, {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{sid}.npz", task=TASKS.index(scn["task"]), scenario=sid,
                        **{k: np.asarray(v) for k, v in buf.items()})
    return sid, len(buf["reward"]), int(np.sum(buf["fail"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--only", default="")
    ap.add_argument("--procs", type=int, default=7)
    a = ap.parse_args()
    import benchmark as B
    ids = [s["id"] for s in B.SCENARIOS if not a.only or s["id"] in a.only.split(",")]
    with mp.Pool(min(a.procs, len(ids))) as pool:
        for sid, n, nf in pool.imap_unordered(collect_scenario, [(s, a.episodes, 100 + k) for k, s in enumerate(ids)]):
            print(f"done {sid}: {n} steps, {nf} failure steps", flush=True)
