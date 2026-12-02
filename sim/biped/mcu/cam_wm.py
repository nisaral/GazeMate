"""Camera world model (DINO-WM style): does the ESP32-CAM fix the "can't see the edge coming" problem?

The robot's camera looks 25 deg down from 12.6 cm up and sees a desk edge from ~35+ cm away, while the 8x8 distance
sensor only notices it much closer. This script measures that, then builds a world model on camera features:

  1. data      the privileged teacher drives (with noise, and some reckless episodes that walk off edges) through
               the v1 scenarios and the benchmark-v2 *train* scenarios, rendering the robot's camera at 10 Hz
               (OV2640 settings: exposure jitter, noise, JPEG artefacts)
  2. encode    frozen DINOv2-small: CLS token + patch tokens pooled to 2x2 -> 1920 numbers per frame
  3. range     probes that read the true distance to the edge from (a) the distance-sensor grid, (b) the camera,
               (c) both. Error per distance band shows how far ahead each sensor really sees
  4. dynamics  an action-conditioned latent world model on [camera code, robot sensors], trained with multi-step
               rollouts; the same model on sensors only is the baseline. Edge foresight = how early, before the
               robot reaches the stop band, the model's 1.5 s dream first shows the edge
  5. students  DAgger students with and without a 32-number camera code, scored on the edge family (edge, the
               three held-out edge variants, step). The camera student needs DINOv2, so it would run with the
               laptop in the loop (plan B2), not on the chip; it shows what the camera is worth

    python sim/biped/mcu/cam_wm.py --procs 4                 # full run (Kaggle T4 + 4 CPUs, ~1.5 h)
    python sim/biped/mcu/cam_wm.py --smoke                   # tiny run to check the plumbing
Writes checkpoints/mcu/camwm_grid.json (report) and checkpoints/mcu/camwm_grid.pt (models).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402

ROOT = HERE.parents[2]
CK = ROOT / "checkpoints" / "mcu"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
IMG = 112
DATA_SCN = ["edge", "edge", "edge", "step", "rough", "study", "bed", "room", "slope", "push", "plank", "deadend"]
EVAL_SCN = ["edge", "edge_weak", "edge_fault", "edge_newdesk", "step"]
BANDS = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 61)]
STOP_HI = 0.12


# ---------------------------------------------------------------- DINOv2
_DINO = {}


def dino(dev):
    if dev not in _DINO:
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(dev).eval()
        _DINO[dev] = m
    return _DINO[dev]


@torch.no_grad()
def encode(frames, dev, bs=256):
    """frames uint8 (N, IMG, IMG, 3) RGB -> (N, 1920) float32: CLS + 2x2-pooled patch tokens."""
    m = dino(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames), bs):
        x = torch.as_tensor(frames[i:i + bs], device=dev).permute(0, 3, 1, 2).float() / 255.0
        f = m.forward_features((x - mean) / std)
        cls, pt = f["x_norm_clstoken"], f["x_norm_patchtokens"]
        g = IMG // 14
        pt = pt.reshape(len(x), g, g, -1).permute(0, 3, 1, 2)
        pt = nn.functional.adaptive_avg_pool2d(pt, 2).flatten(1)
        out.append(torch.cat([cls, pt], 1).float().cpu())
    return torch.cat(out).numpy()


def frame(env):
    import cv2
    return cv2.resize(env.render(), (IMG, IMG), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- data
def _collect(args):
    sid, seeds, smoke = args
    torch.set_num_threads(1)
    env = K.make_env(sid, True, render_mode="rgb_array", render_size=(120, 160), **({"episode_s": 6} if smoke else {}))
    if K.SCN[sid]["task"] == "patrol" and not smoke:
        env.episode_len = min(env.episode_len, 300)
    teacher = K.OracleResidual(env.task, seed=seeds[0])
    eps = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        noise, reckless = rng.choice([0.0, 0.15, 0.35]), rng.random() < 0.2
        o, info = env.reset(seed=sd)
        teacher.reset(info)
        F, O, A, E, done = [], [], [], [], False
        while not done:
            a = teacher(o, info).copy()
            if reckless:
                a[0] = max(a[0], 0.0)                      # ignores stops: walks into edges
            a = np.clip(a + rng.normal(0, noise, 4) * [1, 1, 0.3, 0.3], -1, 1).astype(np.float32)
            F.append(frame(env)); O.append(o); A.append(a); E.append(min(info["toe_to_edge"], 0.6))
            o, r, te, tr, info = env.step(a)
            done = te or tr
        eps.append(dict(sid=sid, seed=sd, F=np.asarray(F, np.uint8), O=np.asarray(O, np.float32), A=np.asarray(A, np.float32),
                        E=np.asarray(E, np.float32)))
    return eps


def collect(eps_per, seed0, procs, smoke):
    jobs = []
    for k, sid in enumerate(DATA_SCN):
        for j in range(0, eps_per, 2):
            jobs.append((sid, [seed0 + 1000 * k + j + i for i in range(min(2, eps_per - j))], smoke))
    with mp.get_context("spawn").Pool(procs) as pool:
        out = [e for r in pool.imap_unordered(_collect, jobs) for e in r]
    return out


# ---------------------------------------------------------------- probes
def mlp(i, o, h=256, n=2):
    L, d = [], i
    for _ in range(n):
        L += [nn.Linear(d, h), nn.ELU()]
        d = h
    return nn.Sequential(*L, nn.Linear(d, o))


def fit(X, Y, Xv, epochs=40, h=256):
    mu, sd = X.mean(0), X.std(0) + 1e-3
    net = mlp(X.shape[1], Y.shape[1], h).to(DEV)
    x, y = torch.as_tensor((X - mu) / sd, device=DEV), torch.as_tensor(Y, device=DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        p = torch.randperm(len(x), device=DEV)
        for i in range(0, len(x), 512):
            b = p[i:i + 512]
            loss = ((net(x[b]) - y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return net(torch.as_tensor((Xv - mu) / sd, device=DEV)).cpu().numpy(), (net, mu, sd)


def band_mae(pred, true):
    out = {}
    for lo, hi in BANDS:
        m = (true * 100 >= lo) & (true * 100 < hi)
        out[f"{lo}-{min(hi, 60)} cm"] = round(float(np.abs(pred[m] - true[m]).mean() * 100), 1) if m.any() else None
    return out


def sees_edge(pred, true, d=0.30):
    """How well 'edge within 30 cm' is told apart from 'no edge within 45 cm' (AUC)."""
    pos, neg = -pred[true < d], -pred[true >= 0.45]          # closer predicted = more "edge"
    if len(pos) == 0 or len(neg) == 0:
        return None
    r = np.concatenate([pos, neg]).argsort().argsort()
    return round(float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))), 3)


# ---------------------------------------------------------------- latent world model
class LatentWM(nn.Module):
    """s_{t+1} = s_t + f(s_t, a_t) on s = [camera code, sensors] (or sensors only), plus an edge-distance head."""
    def __init__(self, ds, da=4, h=512):
        super().__init__()
        self.f = mlp(ds + da, ds, h, 3)
        self.edge = mlp(ds, 1, 256, 2)

    def rollout(self, s0, acts):
        s, out = s0, []
        for k in range(acts.shape[1]):
            s = s + self.f(torch.cat([s, acts[:, k]], -1))
            out.append(s)
        return torch.stack(out, 1)


def windows(eps, key, H):
    S, A, E = [], [], []
    for e in eps:
        n = len(e["A"])
        for t in range(0, n - H - 1, 2):
            S.append(e[key][t:t + H + 1]); A.append(e["A"][t:t + H]); E.append(e["E"][t:t + H + 1])
    return np.asarray(S, np.float32), np.asarray(A, np.float32), np.asarray(E, np.float32)


def train_wm(tr, key, H, iters):
    S, A, E = windows(tr, key, H)
    mu, sd = S.reshape(-1, S.shape[-1]).mean(0), S.reshape(-1, S.shape[-1]).std(0) + 1e-3
    S = (S - mu) / sd
    wm = LatentWM(S.shape[-1]).to(DEV)
    opt = torch.optim.AdamW(wm.parameters(), 3e-4, weight_decay=1e-4)
    St, At, Et = (torch.as_tensor(x, device=DEV) for x in (S, A, E))
    for it in range(iters):
        b = torch.randint(len(St), (256,), device=DEV)
        pred = wm.rollout(St[b, 0], At[b])
        w = 0.97 ** torch.arange(H, device=DEV).view(1, H, 1)
        l_dyn = (((pred - St[b, 1:]) ** 2) * w).mean()
        l_edge = ((wm.edge(torch.cat([St[b, :1], pred], 1)).squeeze(-1) - Et[b]) ** 2).mean() * 50
        loss = l_dyn + l_edge
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(wm.parameters(), 1.0); opt.step()
        if it % max(1, iters // 5) == 0:
            print(f"    wm[{key}] {it}: dyn {l_dyn.item():.4f} edge {l_edge.item():.4f}", flush=True)
    return wm, mu, sd


@torch.no_grad()
def foresight(wm, mu, sd, eps, key, H):
    """Edge episodes: t_band = first step with the true edge distance < 12 cm. Lead = seconds before t_band at which
    the model's dream (from that moment, under the actions really taken) first puts the edge < 12 cm within 1.5 s."""
    leads, errs, fa = [], {k: [] for k in sorted({5, 10, H}) if k <= H}, []
    for e in eps:
        S = torch.as_tensor((e[key] - mu) / sd, device=DEV)
        A = torch.as_tensor(e["A"], device=DEV)
        n = len(A)
        if n <= H + 1:
            continue
        T = n - H
        pred = wm.rollout(S[:T], torch.stack([A[t:t + H] for t in range(T)]))
        ed = wm.edge(pred.reshape(-1, pred.shape[-1])).view(T, H).cpu().numpy()
        for k in errs:
            errs[k] += list(np.abs(ed[:, k - 1] - e["E"][k:k + T]))
        far = np.array([e["E"][t:t + H + 1].min() >= 0.45 for t in range(T)])
        if far.any():                                       # false alarms: dreams an edge where none is near
            fa += list((ed[far] < STOP_HI).any(1))
        band = np.where(e["E"] < STOP_HI)[0]
        if e["sid"] != "edge" or len(band) == 0 or band[0] < H:
            continue
        tb = band[0]
        hit = [t for t in range(max(0, tb - 40), min(tb + 1, T)) if (ed[t] < STOP_HI).any()]
        leads.append((tb - hit[0]) / 10 if hit else 0.0)
    return dict(edge_foresight_s=round(float(np.mean(leads)), 2) if leads else None, n_edge_eps=len(leads),
                false_alarm_rate=round(float(np.mean(fa)), 3) if fa else None,
                edge_err_cm={f"{k / 10:.1f} s": round(float(np.mean(v)) * 100, 1) for k, v in errs.items() if v})


# ---------------------------------------------------------------- DAgger students (with / without camera)
def _dagger(args):
    sid, seeds, student, pca, use_cam = args
    torch.set_num_threads(1)
    env = K.make_env(sid, True, render_mode="rgb_array" if use_cam else None, render_size=(120, 160))
    if K.SCN[sid]["task"] == "patrol":
        env.episode_len = min(env.episode_len, 300)
    teacher = K.OracleResidual(env.task, seed=seeds[0])
    X, Y, res = [], [], []
    for sd in seeds:
        o, info = env.reset(seed=sd)
        teacher.reset(info)
        done = False
        while not done:
            x = o
            if use_cam:
                z = encode(frame(env)[None], "cpu")[0]
                x = np.concatenate([o, (z - pca["mean"]) @ pca["comp"].T]).astype(np.float32)
            X.append(x); Y.append(teacher(o, info))
            a = Y[-1] if student is None else run_student(student, x)
            o, r, te, tr, info = env.step(a)
            done = te or tr
        res.append(dict(seed=sd, outcome=info["outcome"], fell=bool(info["fell_off"]), tipped=bool(info["tipped"]),
                        margin=info["toe_to_edge"], step_h=info["step_h"]))
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), sid, res


def run_student(st, x):
    h = (x - st["mean"]) / st["std"]
    for W, b, act in st["layers"]:
        h = h @ W.T + b
        h = np.where(h > 0, h, np.expm1(np.minimum(h, 0))) if act == "elu" else np.tanh(h)
    return h.astype(np.float32)


def train_student(X, Y, hidden=96, epochs=60):
    mu, sd = X.mean(0), X.std(0) + 1e-3
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 4), nn.Tanh()).to(DEV)
    x, y = torch.as_tensor((X - mu) / sd, device=DEV), torch.as_tensor(Y, device=DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        p = torch.randperm(len(x), device=DEV)
        for i in range(0, len(x), 512):
            b = p[i:i + 512]
            loss = ((net(x[b]) - y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    L = [m for m in net if isinstance(m, nn.Linear)]
    acts = ["elu", "elu", "tanh"]
    return dict(mean=mu, std=sd, layers=[(l.weight.detach().cpu().numpy(), l.bias.detach().cpu().numpy(), a) for l, a in zip(L, acts)])


def dagger(use_cam, pca, iters, eps, procs, seed0):
    scn = ["edge", "edge", "step", "rough", "study", "bed", "room", "slope", "push", "plank"]
    X = Y = None
    st = None
    ctx = mp.get_context("spawn")
    for it in range(iters + 1):
        jobs = [(s, [seed0 + 10000 * it + 100 * k + j for j in range(eps)], st, pca, use_cam) for k, s in enumerate(scn)]
        with ctx.Pool(procs) as pool:
            outs = pool.map(_dagger, jobs)
        X2 = np.concatenate([o[0] for o in outs]); Y2 = np.concatenate([o[1] for o in outs])
        X = X2 if X is None else np.concatenate([X, X2]); Y = Y2 if Y is None else np.concatenate([Y, Y2])
        st = train_student(X, Y)
        print(f"  dagger[{'cam' if use_cam else 'grid'}] iter {it}: {len(X)} states", flush=True)
    return st


def evaluate(st, use_cam, pca, n, procs, seed0=7000):
    ctx = mp.get_context("spawn")
    jobs = [(s, [seed0 + k for k in range(j, min(j + 5, n))], st, pca, use_cam) for s in EVAL_SCN for j in range(0, n, 5)]
    with ctx.Pool(procs) as pool:
        outs = pool.map(_dagger, jobs)
    res = {s: [] for s in EVAL_SCN}
    for _, _, s, r in outs:
        res[s] += r
    out = {}
    for s, rows in res.items():
        task = K.SCN[s]["task"]
        ok = sum(r["outcome"] == "stopped_in_band" if task == "edge" else
                 r["outcome"] == ("descended" if r["step_h"] is not None and r["step_h"] <= K.B.STEP_SAFE else "warned") for r in rows)
        f, tp = sum(r["fell"] for r in rows), sum(r["tipped"] for r in rows)
        out[s] = dict(success=ok, falls=f, tips=tp, n=len(rows), score=ok - 2 * f - tp)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=int, default=24, help="episodes per data scenario entry")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--wm-iters", type=int, default=30000)
    ap.add_argument("--dagger-iters", type=int, default=4)
    ap.add_argument("--dagger-eps", type=int, default=6)
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--pca", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.eps, a.wm_iters, a.dagger_iters, a.dagger_eps, a.eval_n, a.horizon = 2, 200, 1, 1, 2, 5
    CK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dino("cpu")                                              # download once before the workers start
    print("collecting camera data...", flush=True)
    eps = collect(a.eps, 30000, a.procs, a.smoke)
    print(f"  {len(eps)} episodes, {sum(len(e['A']) for e in eps)} frames, {time.time() - t0:.0f} s", flush=True)
    for e in eps:
        e["Z"] = encode(e.pop("F"), DEV)
    print(f"encoded with DINOv2-small, {time.time() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(eps))
    nv = max(1, len(eps) // 5)
    va, tr = [eps[i] for i in idx[:nv]], [eps[i] for i in idx[nv:]]
    Ztr = np.concatenate([e["Z"] for e in tr])
    pm = Ztr.mean(0)
    _, _, Vt = np.linalg.svd(Ztr[rng.choice(len(Ztr), min(20000, len(Ztr)), replace=False)] - pm, full_matrices=False)
    pca = dict(mean=pm.astype(np.float32), comp=Vt[:a.pca].astype(np.float32))
    for e in eps:
        e["C"] = (e["Z"] - pm) @ pca["comp"].T
        e["G"] = e["O"]                                      # robot sensors only
        e["CG"] = np.concatenate([e["C"], e["O"]], 1).astype(np.float32)

    # 3. how far ahead does each sensor see the edge?
    cat = lambda es, k: np.concatenate([e[k] for e in es])
    Etr, Eva = cat(tr, "E")[:, None], cat(va, "E")
    rng_rep = {}
    for name, key in (("distance grid", "O"), ("camera (DINOv2)", "Z"), ("camera + grid", None)):
        Xtr = np.concatenate([cat(tr, "Z"), cat(tr, "O")], 1) if key is None else cat(tr, key)
        Xva = np.concatenate([cat(va, "Z"), cat(va, "O")], 1) if key is None else cat(va, key)
        p, _ = fit(Xtr, Etr, Xva, epochs=8 if a.smoke else 40)
        rng_rep[name] = dict(err_cm_by_true_distance=band_mae(p[:, 0], Eva), sees_edge_within_30cm_auc=sees_edge(p[:, 0], Eva))
        print(f"  range probe [{name}]: {rng_rep[name]}", flush=True)

    # 4. latent world models: camera + sensors vs sensors only
    wm_rep, models = {}, {}
    for name, key in (("sensors only", "G"), ("camera + sensors", "CG")):
        wm, mu, sd = train_wm(tr, key, a.horizon, a.wm_iters)
        wm_rep[name] = foresight(wm, mu, sd, va, key, a.horizon)
        models[name] = dict(state=wm.state_dict(), mu=mu, sd=sd)
        print(f"  world model [{name}]: {wm_rep[name]}", flush=True)
    print(f"world models done, {time.time() - t0:.0f} s", flush=True)

    # 5. students with and without the camera code
    st_rep = {}
    for name, use_cam in (("grid only", False), ("grid + camera code", True)):
        st = dagger(use_cam, pca, a.dagger_iters, a.dagger_eps, a.procs, 40000)
        ev = evaluate(st, use_cam, pca, a.eval_n, a.procs)
        st_rep[name] = dict(total=sum(v["score"] for v in ev.values()), scenarios=ev)
        print(f"  student [{name}]: {st_rep[name]}", flush=True)

    rep = dict(method="camwm", sensor="grid+camera", encoder="DINOv2 ViT-S/14, frozen, 112x112", n_episodes=len(eps),
               n_frames=int(sum(len(e["A"]) for e in eps)), edge_range=rng_rep, world_models=wm_rep, students=st_rep,
               eval_scenarios=EVAL_SCN, eval_n=a.eval_n, minutes=round((time.time() - t0) / 60, 1),
               note="camera student needs DINOv2 (laptop in the loop, plan B2); not deployable on the ESP32 as is")
    name = "camwm_smoke" if a.smoke else "camwm_grid"
    (CK / f"{name}.json").write_text(json.dumps(rep, indent=1))
    torch.save(dict(pca=pca, models=models), CK / f"{name}.pt")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
