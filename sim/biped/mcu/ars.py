"""Augmented Random Search (Mania et al. 2018): a *linear* residual policy, a = clip(M (obs - mean) / std, -1, 1).

The cheapest policy there is: one matrix (4 x ~37 numbers), a few hundred bytes, microseconds on any MCU.
ARS V2-t: random directions, antithetic rollouts, keep the top-b directions, step scaled by their reward std,
online observation normalisation.

    python sim/biped/mcu/ars.py --grid --iters 150 --dirs 16 --procs 4
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402
import export as X  # noqa: E402

ROOT = HERE.parents[2]
CK, FW = ROOT / "checkpoints" / "mcu", ROOT / "firmware" / "policies"
_ENVS = {}


def _episode(args):
    M, mean, std, grid, sid, seed = args
    key = (sid, grid)
    if key not in _ENVS:
        _ENVS[key] = K.make_env(sid, grid)
    env = _ENVS[key]
    obs, _ = env.reset(seed=seed)
    ret, done, seen = 0.0, False, []
    while not done:
        seen.append(obs)
        a = np.clip(M @ ((obs - mean) / std), -1, 1)
        obs, r, term, trunc, _ = env.step(a)
        ret += r
        done = term or trunc
    return ret, np.asarray(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--dirs", type=int, default=16)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--eval-n", type=int, default=10)
    a = ap.parse_args()
    tag = "grid" if a.grid else "beam"
    CK.mkdir(parents=True, exist_ok=True); FW.mkdir(parents=True, exist_ok=True)
    env0 = K.make_env(K.SID[0], a.grid)
    nin, nout = env0.observation_space.shape[0], env0.action_space.shape[0]
    M = np.zeros((nout, nin))
    mean, var, count = np.zeros(nin), np.ones(nin), 1e-4
    rng = np.random.default_rng(0)
    pool = mp.Pool(a.procs)
    t0 = time.time()
    for it in range(a.iters):
        std = np.sqrt(var) + 1e-3
        deltas = rng.normal(size=(a.dirs, nout, nin))
        sid = [K.SID[rng.integers(len(K.SID))] for _ in range(a.dirs)]
        seeds = rng.integers(1 << 30, size=a.dirs)
        jobs = []
        for k in range(a.dirs):                       # antithetic pair: same scenario and seed
            jobs.append((M + a.noise * deltas[k], mean, std, a.grid, sid[k], int(seeds[k])))
            jobs.append((M - a.noise * deltas[k], mean, std, a.grid, sid[k], int(seeds[k])))
        out = pool.map(_episode, jobs)
        R = np.array([r for r, _ in out]).reshape(a.dirs, 2)
        allobs = np.concatenate([o for _, o in out])
        n = len(allobs)                               # online normaliser update
        d = allobs.mean(0) - mean
        tot = count + n
        mean = mean + d * n / tot
        var = (var * count + allobs.var(0) * n + d ** 2 * count * n / tot) / tot
        count = tot
        best = np.argsort(-R.max(1))[:a.top]
        sr = R[best].std() + 1e-6
        M = M + a.step / (a.top * sr) * np.einsum("k,kij->ij", R[best, 0] - R[best, 1], deltas[best])
        if it % 10 == 0 or it == a.iters - 1:
            print(f"iter {it:4d} | mean return {R.mean():7.2f} | best {R.max():7.2f} | {time.time() - t0:.0f} s", flush=True)
    pool.close()
    std = np.sqrt(var) + 1e-3
    actor = dict(layers=[(M.astype(np.float32), np.zeros(nout, np.float32), "none")], mean=mean.astype(np.float32), std=std.astype(np.float32))
    np.savez(CK / f"ars_{tag}.npz", M=M, mean=mean, std=std)
    lin = lambda o: np.clip(X.fp32_forward(actor, o), -1, 1)
    calib = np.random.default_rng(1).normal(mean, std, (2000, nin)).astype(np.float32)
    q = X.quantize(actor, calib)
    h = X.write_header(q, FW / f"policy_ars_{tag}.h", "policy", note=f"ARS linear residual policy, {tag} sensor (clip output to [-1,1])")
    i8 = X.Int8Actor(q)
    fp = K.evaluate(lin, a.grid, a.eval_n)
    q8 = K.evaluate(lambda o: np.clip(i8(o), -1, 1), a.grid, a.eval_n)
    rep = dict(method="ars", sensor=tag, iters=a.iters, cost=X.cost(actor), c_parity=X.c_parity(q, h, calib[:300]),
               fp32={k: v["headline"] for k, v in fp.items()}, int8={k: v["headline"] for k, v in q8.items()},
               score_fp32=K.score(fp), score_int8=K.score(q8), minutes=round((time.time() - t0) / 60, 1))
    (CK / f"ars_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
