"""Flow-matching teacher -> tiny int8 student (on-policy distillation), for the ESP32.

Stage 1  A conditional flow-matching policy (velocity field over actions, 10 Euler steps; Lipman et al. 2023,
         the action-generation family behind pi0 / diffusion policies) imitates the privileged teacher on the robot's
         own sensors, with DAgger rounds where the flow policy drives. Unlike a mean-squared-error policy it does not
         average "stop" and "go" into a slow shuffle; it picks one mode.
Stage 2  On-policy distillation (FastOPD-style, 2026): a 64x64 MLP student drives, the flow teacher labels every visited
         state with a deterministic one-shot sample (fixed noise), the dataset grows, the student is retrained.
Only the student ships (int8).

    python sim/biped/mcu/flow_distill.py --grid
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402
import export as X  # noqa: E402
from distill import save_actor, train as train_mlp  # noqa: E402

ROOT = HERE.parents[2]
CK, FW = ROOT / "checkpoints" / "mcu", ROOT / "firmware" / "policies"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
A = 4


class FlowPolicy(nn.Module):
    def __init__(self, D, h=256, steps=10):
        super().__init__()
        self.steps = steps
        self.net = nn.Sequential(nn.Linear(D + A + 16, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, A))
        self.register_buffer("om", torch.zeros(D)); self.register_buffer("os", torch.ones(D))
        self.register_buffer("freq", torch.arange(1, 9).float() * np.pi)

    def v(self, x, t, o):
        te = torch.cat([torch.sin(t * self.freq), torch.cos(t * self.freq)], -1)
        return self.net(torch.cat([x, te, (o - self.om) / self.os], -1))

    def loss(self, o, a1):
        x0 = torch.randn_like(a1)
        t = torch.rand(len(a1), 1, device=a1.device)
        xt = (1 - t) * x0 + t * a1
        return ((self.v(xt, t, o) - (a1 - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, o, x0=None):
        x = torch.zeros(len(o), A, device=o.device) if x0 is None else x0
        dt = 1.0 / self.steps
        for k in range(self.steps):
            t = torch.full((len(o), 1), k * dt, device=o.device)
            x = x + dt * self.v(x, t, o)
        return x.clamp(-1, 1)


def _roll(args):
    sid, grid, seeds, driver, label = args            # driver/label: None (oracle) | ("flow", state, D) | ("mlp", npz)
    torch.set_num_threads(1)
    import common as K2
    env = K2.make_env(sid, grid)

    def make(spec):
        if spec is None:
            return None
        if spec[0] == "flow":
            f = FlowPolicy(spec[2]); f.load_state_dict(spec[1]); f.eval()
            return lambda o: f.sample(torch.as_tensor(o, dtype=torch.float32)[None])[0].numpy()
        d = np.load(spec[1], allow_pickle=True)
        act = dict(layers=list(d["layers"]), mean=d["mean"], std=d["std"])
        return lambda o: X.fp32_forward(act, o)
    drive, lab = make(driver), make(label)
    O, Y = [], []
    for sd in seeds:
        obs, info = env.reset(seed=int(sd))
        teacher = K2.OracleResidual(env.task, seed=int(sd)); teacher.reset(info)
        done = False
        while not done:
            y = teacher(obs, info) if lab is None else lab(obs)
            O.append(obs); Y.append(np.asarray(y, np.float32))
            a = y if drive is None else drive(obs)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
    return np.asarray(O, np.float32), np.asarray(Y, np.float32)


def gather(grid, eps, rnd, driver, label, procs):
    jobs = [(sid, grid, [70000 + 1000 * rnd + 100 * k + j for j in range(eps)], driver, label) for k, sid in enumerate(K.SID)]
    with mp.get_context("spawn").Pool(min(procs, len(jobs))) as pool:
        out = pool.map(_roll, jobs)
    return np.concatenate([o for o, _ in out]), np.concatenate([y for _, y in out])


def fit_flow(f, O, Y, epochs=40):
    f.om.copy_(torch.as_tensor(O.mean(0))); f.os.copy_(torch.as_tensor(O.std(0) + 1e-2))
    f.to(DEV).train()
    o, y = torch.as_tensor(O, device=DEV), torch.as_tensor(Y, device=DEV)
    opt = torch.optim.AdamW(f.parameters(), 3e-4, weight_decay=1e-5)
    for ep in range(epochs):
        perm = torch.randperm(len(o), device=DEV)
        for i in range(0, len(o), 1024):
            idx = perm[i:i + 1024]
            l = f.loss(o[idx], y[idx])
            opt.zero_grad(); l.backward(); opt.step()
    f.cpu().eval()
    return float(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--teacher-rounds", type=int, default=4)
    ap.add_argument("--student-rounds", type=int, default=4)
    ap.add_argument("--eps", type=int, default=12)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--eval-n", type=int, default=20)
    a = ap.parse_args()
    tag = "grid" if a.grid else "beam"
    CK.mkdir(parents=True, exist_ok=True); FW.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[flow/{tag} {time.time() - t0:5.0f}s] {s}", flush=True)
    D = K.make_env(K.SID[0], a.grid).observation_space.shape[0]
    flow = FlowPolicy(D)
    O, Y = gather(a.grid, a.eps, 0, None, None, a.procs)                       # oracle drives and labels
    for r in range(1, a.teacher_rounds + 1):
        l = fit_flow(flow, O, Y)
        log(f"flow teacher round {r}: {len(O)} states, loss {l:.4f}")
        if r < a.teacher_rounds:                                               # DAgger: flow drives, oracle labels
            O2, Y2 = gather(a.grid, a.eps, r, ("flow", flow.state_dict(), D), None, a.procs)
            O, Y = np.concatenate([O, O2]), np.concatenate([Y, Y2])
    torch.save(flow.state_dict(), CK / f"flow_teacher_{tag}.pt")
    flow_pol = lambda o: flow.sample(torch.as_tensor(o, dtype=torch.float32)[None])[0].numpy()
    # stage 2: on-policy distillation into the tiny student
    So, Sy = gather(a.grid, a.eps, 10, ("flow", flow.state_dict(), D), ("flow", flow.state_dict(), D), a.procs)
    npz = CK / f"flowstudent_{tag}.npz"
    for r in range(1, a.student_rounds + 1):
        actor, l = train_mlp(So, Sy)
        save_actor(actor, npz)
        log(f"student round {r}: {len(So)} states, loss {l:.4f}")
        if r < a.student_rounds:                                               # student drives, flow teacher labels
            O2, Y2 = gather(a.grid, a.eps, 10 + r, ("mlp", str(npz)), ("flow", flow.state_dict(), D), a.procs)
            So, Sy = np.concatenate([So, O2]), np.concatenate([Sy, Y2])
    q = X.quantize(actor, So[np.random.default_rng(0).choice(len(So), min(4000, len(So)), replace=False)])
    h = X.write_header(q, FW / f"policy_flowstudent_{tag}.h", "policy", note=f"flow-matching teacher -> on-policy distilled student, {tag} sensor")
    teach = K.evaluate(flow_pol, a.grid, max(4, a.eval_n // 4))
    fp = K.evaluate(lambda o: X.fp32_forward(actor, o), a.grid, a.eval_n)
    i8 = K.evaluate(X.Int8Actor(q), a.grid, a.eval_n)
    rep = dict(method="flowstudent", sensor=tag, cost=X.cost(actor), c_parity=X.c_parity(q, h, So[:300]),
               teacher={k: v["headline"] for k, v in teach.items()}, score_teacher=K.score(teach),
               fp32={k: v["headline"] for k, v in fp.items()}, int8={k: v["headline"] for k, v in i8.items()},
               score_fp32=K.score(fp), score_int8=K.score(i8), minutes=round((time.time() - t0) / 60, 1))
    (CK / f"flowstudent_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
