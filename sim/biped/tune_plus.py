"""Tune the Biped+ (v3.2, knee servos) gait and knee reflexes by random search in the full env.

Score per config, over 3 randomised robots: forward speed on a flat desk (cm/s), minus 3 per tip-over, plus 1 per
slope run that doesn't tip. Writes sim/biped/gait_plus.json (merged over the v3.1 tuned gait).
    python sim/biped/tune_plus.py --n 120 --procs 8
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "gait_plus.json"
SPACE = dict(knee_crouch=(-0.2, 0.35), knee_lift=(0.0, 0.4), knee_lean=(-1.0, 1.0), ankle_amp=(0.18, 0.40),
             hip_amp=(0.35, 0.75), period=(0.6, 1.1))


def trial(args):
    gp, seed = args
    from biped_env import BipedEnv, tuned_gait
    g = dict(tuned_gait(), **gp)
    out = []
    for task, world, kw in (("walk", "desk", {}), ("walk", "slope", {})):
        env = BipedEnv(task=task, world=world, robot="biped_plus", gait_params=g, episode_s=12, obs_mode="mcu", action_mode="residual")
        o, i = env.reset(seed=seed)
        x0, y0, yaw0 = i["x"], i["y"], i["yaw"]
        done = False
        while not done:
            o, r, te, tr, i = env.step(np.zeros(4))
            done = te or tr
        fwd = (i["x"] - x0) * np.cos(yaw0) + (i["y"] - y0) * np.sin(yaw0)
        out.append((fwd / (env.t / 10) * 100, i["tipped"] or i["fell_off"]))
    (sp, tip), (_, tip_s) = out
    return sp - 3 * tip + (0 if tip_s else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cands = [dict(knee_crouch=0.15, knee_lift=0.0, knee_lean=0.0, knee_side=1.0)]
    for _ in range(a.n):
        c = {k: float(rng.uniform(*v)) for k, v in SPACE.items()}
        c["knee_side"] = float(rng.choice([-1.0, 1.0]))
        cands.append(c)
    with Pool(a.procs) as pool:
        jobs = [(c, s) for c in cands for s in (1, 2, 3)]
        res = pool.map(trial, jobs)
    sc = np.array(res).reshape(len(cands), 3).mean(1)
    order = np.argsort(-sc)
    for k in order[:8]:
        print(round(sc[k], 2), {kk: round(v, 3) for kk, v in cands[k].items()}, flush=True)
    best = cands[order[0]]
    with Pool(a.procs) as pool:                                   # re-check the top 5 on 8 fresh robots
        top = [cands[k] for k in order[:5]]
        res = pool.map(trial, [(c, s) for c in top for s in range(100, 108)])
    sc2 = np.array(res).reshape(len(top), 8).mean(1)
    best = top[int(np.argmax(sc2))]
    print("re-check", np.round(sc2, 2).tolist(), "best", best)
    OUT.write_text(json.dumps(dict(best, score=round(float(sc2.max()), 2)), indent=1))


if __name__ == "__main__":
    main()
