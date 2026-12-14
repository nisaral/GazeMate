"""Benchmark v2: every trained brain, 14 scenarios (the original 6 + 8 new), 50 runs each, with honest error bars.

Per run the score is the same as the leaderboard's: success (1/0) - 2 x fell - tipped. From those per-run scores:
    per scenario   mean score, with a 95% bootstrap confidence interval
    suites         "v1" (the original 6), "train" (new, open for training), "heldout" (new, never train on),
                   each as points per 20 runs per scenario (so v1 stays on the old 0-120 scale), with a stratified
                   bootstrap 95% CI
    IQM            interquartile mean of the per-scenario mean scores over all 14 (rliable, Agarwal et al. 2021)
    P(improve)     probability that a random run of brain A beats a random run of brain B, averaged over scenarios
All brains run int8 (as on the chip). The int8 scales are recalibrated here from 3000 observations of the brain
driving itself, so they can differ a little from the exported header's.

    python sim/biped/mcu/bench_v2.py --n 50 --procs 12           # all brains
    python sim/biped/mcu/bench_v2.py --brains wam3_grid,distill_grid --n 10
Writes checkpoints/mcu/bench_v2/<brain>.json (raw per-run rows) and docs/sim/data/bench_v2.json (summary).
"""
import argparse
import functools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402
import export as X  # noqa: E402

ROOT = HERE.parents[2]
CK = ROOT / "checkpoints" / "mcu"
RAW, OUT = CK / "bench_v2", ROOT / "docs" / "sim" / "data" / "bench_v2.json"
SUITES = dict(v1=K.SID, train=[s["id"] for s in K.SCENARIOS_V2 if s["split"] == "train"],
              heldout=[s["id"] for s in K.SCENARIOS_V2 if s["split"] == "heldout"])
ALL = SUITES["v1"] + SUITES["train"] + SUITES["heldout"]
SUITES["tasks"] = K.SID_TASKS                                  # task arena (beyond walking); not in ALL / IQM
STEP_SAFE = K.B.STEP_SAFE


def brains():
    out = [p.stem for p in sorted(CK.glob("*.npz")) if (CK / f"{p.stem}.json").exists()]
    return [f"cpg_{t}" for t in ("grid", "beam")] + ["cpg_plus_grid"] + out


def brain_sids(brain):
    """Scenarios a brain can be scored on: task-arena brains have their own observation layout."""
    if brain.startswith("cpg_"):
        return ALL + (K.SID_TASKS if brain.endswith("_grid") else [])
    js = json.loads((CK / f"{brain}.json").read_text())
    own = [x for x in js.get("sids", []) if x in K.SID_TASKS or x in K.SID_TASKS8]
    return own if own else ALL


@functools.lru_cache(maxsize=4)
def load(brain):
    """-> (callable obs -> action, grid flag, cam_edge flag)."""
    grid = brain.endswith("_grid")
    if brain.startswith("cpg_"):
        return (lambda o: np.zeros(4, np.float32)), grid, False
    js = json.loads((CK / f"{brain}.json").read_text())
    cam_edge = bool(js.get("cam_edge"))
    d = np.load(CK / f"{brain}.npz", allow_pickle=True)
    if "M" in d.files:                                     # ARS: a linear map, output clipped to [-1, 1]
        M = d["M"].astype(np.float32)
        actor = dict(layers=[(M, np.zeros(M.shape[0], np.float32), "none")], mean=d["mean"], std=d["std"])
    else:
        actor = dict(layers=[tuple(L) for L in d["layers"]], mean=d["mean"], std=d["std"])
    calib = []
    env = K.MixEnv(grid, sids=[s for s in brain_sids(brain) if s in K.SID + K.SID_TASKS], seed=123, cam_edge=cam_edge)
    for ep in range(12):                                   # the brain drives itself; its observations calibrate int8
        o, _ = env.reset(seed=900 + ep)
        done = False
        while not done and len(calib) < 3000:
            calib.append(o)
            o, _, te, tr, _ = env.step(np.clip(X.fp32_forward(actor, o), -1, 1))
            done = te or tr
    i8 = X.Int8Actor(X.quantize(actor, np.asarray(calib)))
    return (lambda o: np.clip(i8(o), -1, 1)), grid, cam_edge


def success(task, r):
    if task in K.TASK_OK:
        return r["outcome"] == K.TASK_OK[task]
    if task == "edge":
        return r["outcome"] == "stopped_in_band"
    if task == "step":
        return r["outcome"] == ("descended" if r["step_h"] is not None and r["step_h"] <= STEP_SAFE else "warned")
    if task == "walk":
        return (not (r["fell"] or r["tipped"])) and r.get("fwd", 1.0) >= 0.03
    return not (r["fell"] or r["tipped"])


def brain_robot(brain):
    if brain.startswith("cpg_"):
        return "biped_plus" if "_plus" in brain else "biped"
    return json.loads((CK / f"{brain}.json").read_text()).get("robot", "biped")


def _job(args):
    brain, sid, seeds = args
    K.ROBOT = brain_robot(brain)
    pol, grid, cam_edge = load(brain)
    env = K.make_env(sid, grid, cam_edge=cam_edge)
    task = K.SCN[sid]["task"]
    n_lanes = len(env.wspec.get("lanes", [])) if task == "step" else 0
    rows = []
    for sd in seeds:
        r = K.run(env, pol, sd, options={"lane": sd % n_lanes} if n_lanes else None)[0]
        ok = bool(success(task, r))
        rows.append(dict(seed=sd, outcome=r["outcome"], fell=bool(r["fell"]), tipped=bool(r["tipped"]),
                         fwd=round(float(r["fwd"]), 4), ok=ok, score=int(ok) - 2 * int(r["fell"]) - int(r["tipped"])))
    return brain, sid, rows


def boot_mean(x, rng, B=2000):
    x = np.asarray(x, float)
    m = x[rng.integers(len(x), size=(B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def iqm(v):
    v = np.sort(np.asarray(v, float))
    n = len(v)
    lo, hi = int(np.floor(n * 0.25)), int(np.ceil(n * 0.75))
    return float(v[lo:hi].mean())


def summarise(raw, rng):
    per = {sid: np.array([r["score"] for r in raw[sid]], float) for sid in ALL + K.SID_TASKS if raw.get(sid)}
    out = dict(scenarios={}, suites={})
    for sid, x in per.items():
        m, lo, hi = boot_mean(x, rng)
        out["scenarios"][sid] = dict(mean=round(m, 3), lo=round(lo, 3), hi=round(hi, 3), n=len(x),
                                     success=int(sum(r["ok"] for r in raw[sid])), falls=int(sum(r["fell"] for r in raw[sid])),
                                     tips=int(sum(r["tipped"] for r in raw[sid])))
    for name, sids in SUITES.items():
        sids = [s for s in sids if s in per]
        if not sids:
            continue
        pts = 20 * sum(per[s].mean() for s in sids)
        bs = [20 * sum(per[s][rng.integers(len(per[s]), size=len(per[s]))].mean() for s in sids) for _ in range(1000)]
        out["suites"][name] = dict(score=round(pts, 1), lo=round(float(np.percentile(bs, 2.5)), 1),
                                   hi=round(float(np.percentile(bs, 97.5)), 1), max=20 * len(sids))
    if not any(s in per for s in ALL):                       # a task-arena-only brain
        out["iqm"] = dict(value=None, lo=None, hi=None)
        return out, per
    means = [per[s].mean() for s in ALL if s in per]
    bs = [iqm([per[s][rng.integers(len(per[s]), size=len(per[s]))].mean() for s in ALL if s in per]) for _ in range(1000)]
    out["iqm"] = dict(value=round(iqm(means), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3))
    return out, per


def p_improve(a, b):
    """P(X_a > X_b) + 0.5 P(X_a = X_b), per scenario from the score distributions, averaged."""
    ps = []
    for sid in ALL:
        if sid in a and sid in b:
            x, y = a[sid][:, None], b[sid][None, :]
            ps.append(float((x > y).mean() + 0.5 * (x == y).mean()))
    return round(float(np.mean(ps)), 3) if ps else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brains", default="")
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=7000, help="new held-out seeds, distinct from the 5000s used in training reports")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    names = a.brains.split(",") if a.brains else brains()
    sids = a.scenarios.split(",") if a.scenarios else ALL + K.SID_TASKS
    RAW.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        jobs = [(b, s, list(range(a.seed0 + k, a.seed0 + min(k + a.chunk, a.n)))) for b in names for s in sids
                if s in brain_sids(b) for k in range(0, a.n, a.chunk)]
        raw = {b: json.loads((RAW / f"{b}.json").read_text()) if (RAW / f"{b}.json").exists() else {} for b in names}
        done_ = {(b, s) for b in names for s in sids if len(raw[b].get(s, [])) >= a.n or s not in brain_sids(b)}
        jobs = [j for j in jobs if (j[0], j[1]) not in done_]
        for b in names:
            for s in sids:
                if (b, s) not in done_:
                    raw[b][s] = []
        raw = {b: {s: v for s, v in r.items() if v or s in brain_sids(b)} for b, r in raw.items()}
        print(f"{len(done_)} brain x scenario pairs already done, {len(jobs)} jobs to run", flush=True)
        t0 = time.time()
        with Pool(a.procs) as pool:
            for i, (b, s, rows) in enumerate(pool.imap_unordered(_job, jobs), 1):
                raw[b][s] += rows
                if i % 20 == 0 or i == len(jobs):
                    print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f} s", flush=True)
                    for bb in names:
                        (RAW / f"{bb}.json").write_text(json.dumps(raw[bb]))
        for b in names:
            for s in sids:
                if s in raw[b]:
                    raw[b][s].sort(key=lambda r: r["seed"])
            (RAW / f"{b}.json").write_text(json.dumps(raw[b]))
    rng = np.random.default_rng(0)
    res, per = {}, {}
    for f in sorted(RAW.glob("*.json")):
        res[f.stem], per[f.stem] = summarise(json.loads(f.read_text()), rng)
    best = max(res, key=lambda b: res[b]["suites"].get("v1", {}).get("score", -1e9) + res[b]["suites"].get("heldout", {}).get("score", 0))
    for b in res:
        res[b]["p_beats_best"] = p_improve(per[b], per[best]) if b != best else None
    scn = {s: dict(title=K.SCN[s]["title"], goal=K.SCN[s]["goal"], task=K.SCN[s]["task"],
                   split=K.SCN[s].get("split", "v1")) for s in ALL + K.SID_TASKS}
    OUT.write_text(json.dumps(dict(n=a.n, seed0=a.seed0, best=best, suites={k: v for k, v in SUITES.items()}, scenarios=scn,
                                   brains=res), indent=1))
    print(f"\n{'brain':22s} {'v1 (/120)':>18s} {'train (/80)':>18s} {'held-out (/80)':>18s} {'IQM':>6s} {'P>best':>6s}")
    for b in sorted(res, key=lambda b: -res[b]["suites"].get("v1", {}).get("score", -1e9)):
        su = res[b]["suites"]
        f = lambda k: f"{su[k]['score']:6.1f} [{su[k]['lo']:5.1f},{su[k]['hi']:5.1f}]" if k in su else " " * 18
        pb = res[b]["p_beats_best"]
        print(f"{b:22s} {f('v1')} {f('train')} {f('heldout')} {res[b]['iqm']['value'] or 0:6.2f} {'' if pb is None else pb:>6}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
