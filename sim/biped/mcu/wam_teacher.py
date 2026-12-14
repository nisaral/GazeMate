"""World-action model (WAM) as teacher -> tiny int8 student, for the ESP32.

A world-action model generates the *future* and the *actions that cause it* together, as one sample: given what the
robot senses now and how well it wants the episode to go, it imagines the next H sensor readings and the H actions
jointly (flow matching over [a_1..a_H, s_1..s_H]). This is the joint video+action / "unified world model" idea
(UniPi, Decision Diffuser, UWM, video-action models 2023-26) at the scale of a 41-number sensor vector:
  * the world half forces the model to understand consequences (what I will sense if I walk on);
  * the action half is read off directly, no separate planner or value function;
  * conditioning on a high return rank (classifier-free guidance) asks for a *good* future, so the model can be
    trained on mixed-quality data (exploration, failures, demonstrations) and still pick the successful mode.

Stage 1  Data: mixed behaviour (exploration, plain gait, privileged-teacher demonstrations) on all scenarios. Every
         timestep gets its discounted return-to-go, ranked within its scenario (0 = worst, 1 = best).
Stage 2  Train the WAM. Receding horizon: each step, generate a 1.5 s future at return rank 0.9, execute action 1.
Stage 3  DAgger into the 64x64 student (the WAM labels what the student visits); the student's own outcomes are
         added to the WAM's data and it is fine-tuned, so it learns from where the student actually goes.
At run time the WAM sees only the robot's sensors. Only the student ships (int8).

    python sim/biped/mcu/wam_teacher.py --grid

v2 (--name wam2), after v1's student spun in place (turn and tilt saturated): the generator ignored the return
condition (one scalar among ~730 inputs; its output barely changed between rank 0.5 and 0.9), and one fixed noise
vector shared by every state gave it a constant left-turn bias. Fixes: FiLM conditioning (time, sensors and return
rank modulate every hidden layer), a zero-noise start (the deterministic central sample), and returns ranked after
a small penalty on turning (--spin-cost) so circling is never the "good" mode.

v3 (--name wam3), after v2 (student 82 fp32 / 76 int8, 14/20 edge stops; the WAM itself 0/10, its per-step
decisions flickered between stop and go):
  * --ensemble K: temporal ensembling (ACT-style). Each step's label averages what the last K generated chunks said
    about *this* step, so a stop decision stays a stop instead of flickering
  * --student-hidden: a wider student (96 instead of 64; ~14 KB int8, still ~0.15 ms on the chip)
  * --qat-epochs: quantization-aware fine-tuning of the student (weights and activations pass through the same
    int8 rounding as policy_step() on the chip, straight-through gradients), to close the fp32 -> int8 gap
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
import wm_actor as W  # noqa: E402
from distill import save_actor, train as train_mlp  # noqa: E402
from wm_teacher import PlannerPolicy, gather  # noqa: E402

ROOT = HERE.parents[2]
CK, FW = ROOT / "checkpoints" / "mcu", ROOT / "firmware" / "policies"
DEV = W.DEV
A = W.A


def fourier(t, n=16):
    f = torch.exp(torch.linspace(0, 4, n // 2, device=t.device))
    return torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], -1)


class WAMNet(nn.Module):
    def __init__(self, D, H, h=512, film=False):
        super().__init__()
        self.D, self.H, self.film = D, H, film
        self.X = H * (A + D)
        if not film:
            self.net = nn.Sequential(nn.Linear(self.X + D + 16 + 2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                     nn.Linear(h, h), nn.SiLU(), nn.Linear(h, self.X))
            return
        self.cond = nn.Sequential(nn.Linear(D + 16 + 16 + 1, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())
        self.inp = nn.Linear(self.X, h)
        self.hid = nn.ModuleList([nn.Linear(h, h) for _ in range(3)])
        self.mod = nn.ModuleList([nn.Linear(256, 2 * h) for _ in range(4)])
        self.out = nn.Linear(h, self.X)

    def forward(self, x, t, s0, rank):
        # rank < 0 = unconditional (dropped) token for classifier-free guidance
        has = (rank >= 0).float()[:, None]
        if not self.film:
            return self.net(torch.cat([x, fourier(t), s0, rank.clamp(min=0)[:, None] * has, has], -1))
        c = self.cond(torch.cat([s0, fourier(t), fourier(rank.clamp(min=0) * 4) * has, has], -1))
        z = self.inp(x)
        for k in range(4):
            g, b = self.mod[k](c).chunk(2, -1)
            z = nn.functional.silu(z * (1 + g) + b)
            if k < 3:
                z = self.hid[k](z)
        return self.out(z)


class Episodes:
    def __init__(self):
        self.eps = []

    def add_dict(self, d, sid_of):
        """d: transition dict with 'ep' (and optionally 'sid'); sid_of(ep_id) -> scenario index if 'sid' missing."""
        ep = d["ep"]
        starts = np.r_[0, np.where(np.diff(ep) != 0)[0] + 1]
        ends = np.r_[starts[1:], len(ep)]
        for s, e in zip(starts, ends):
            sid = int(d["sid"][s]) if "sid" in d else sid_of(int(ep[s]))
            self.eps.append(dict(obs=d["obs"][s:e], act=d["act"][s:e], rew=d["rew"][s:e], sid=sid))

    def tensors(self, H, gamma=0.97, spin_cost=0.0, res_obs=False):
        S0, X_, R, sids = [], [], [], []
        for e in self.eps:
            T = len(e["obs"])
            rtg = np.zeros(T, np.float32)
            g = 0.0
            for t in reversed(range(T)):
                g = e["rew"][t] - spin_cost * abs(float(e["act"][t, 1])) + gamma * g
                rtg[t] = g
            obs_p = np.concatenate([e["obs"], np.repeat(e["obs"][-1:], H + 1, 0)])
            act_p = np.concatenate([e["act"], np.zeros((H, A), np.float32)])
            act_p[T:, 0] = -1.0                                 # after the episode: standing still
            for t in range(T):
                S0.append(e["obs"][t])
                fut_o = obs_p[t + 1:t + H + 1] - e["obs"][t] if res_obs else obs_p[t + 1:t + H + 1]
                X_.append(np.concatenate([act_p[t:t + H].ravel(), fut_o.ravel()]))
                R.append(rtg[t]); sids.append(e["sid"])
        S0, X_, R, sids = np.asarray(S0, np.float32), np.asarray(X_, np.float32), np.asarray(R, np.float32), np.asarray(sids)
        rank = np.zeros_like(R)
        for s in np.unique(sids):                               # return rank within each scenario
            m = sids == s
            rank[m] = (np.argsort(np.argsort(R[m])) / max(1, m.sum() - 1)).astype(np.float32)
        return S0, X_, rank, sids


class WAM:
    """Receding-horizon teacher with the same interface as wm_teacher.Planner (reset / keep / plan)."""
    def __init__(self, D, H=15, steps=10, rank=0.9, guide=1.5, obs_w=0.3, film=False, zero_noise=False, spin_cost=0.0,
                 ensemble=0, ens_decay=0.2, hidden=512, res_obs=False):
        self.D, self.H, self.steps, self.rank, self.guide, self.obs_w = D, H, steps, rank, guide, obs_w
        self.ensemble, self.ens_decay, self.hist = ensemble, ens_decay, []
        self.zero_noise, self.spin_cost, self.res_obs = zero_noise, spin_cost, res_obs
        self.net = WAMNet(D, H, h=hidden, film=film).to(DEV)
        self.mean = torch.zeros(D, device=DEV); self.std = torch.ones(D, device=DEV)
        self.obs_mu = torch.zeros(D, device=DEV); self.obs_sd = torch.ones(D, device=DEV)
        self.noise = None

    def _norm_x(self, X_):
        a, o = X_[:, :self.H * A], X_[:, self.H * A:].reshape(len(X_), self.H, self.D)
        return torch.cat([a, ((o - self.obs_mu) / self.obs_sd).reshape(len(X_), -1)], -1)

    def fit(self, data, iters, log, bs=512, lr=3e-4):
        S0, X_, rank, sids = data.tensors(self.H, spin_cost=self.spin_cost, res_obs=self.res_obs)
        self.mean = torch.as_tensor(S0.mean(0), device=DEV); self.std = torch.as_tensor(S0.std(0) + 1e-2, device=DEV)
        if self.res_obs:
            sub = X_[::max(1, len(X_) // 20000), self.H * A:].reshape(-1, self.D)
            self.obs_mu = torch.zeros(self.D, device=DEV)
            self.obs_sd = torch.as_tensor(sub.std(0) + 1e-2, device=DEV)
        else:
            self.obs_mu, self.obs_sd = self.mean, self.std
        s0 = (torch.as_tensor(S0, device=DEV) - self.mean) / self.std
        x1 = self._norm_x(torch.as_tensor(X_, device=DEV))
        rk = torch.as_tensor(rank, device=DEV)
        order_np = np.argsort(sids, kind="stable")
        _, counts = np.unique(sids[order_np], return_counts=True)
        order = torch.as_tensor(order_np, dtype=torch.long, device=DEV)
        starts = torch.as_tensor(np.r_[0, np.cumsum(counts)[:-1]], dtype=torch.long, device=DEV)
        counts_t = torch.as_tensor(counts, dtype=torch.long, device=DEV)
        n_sids = len(counts_t)
        w = torch.ones(x1.shape[1], device=DEV); w[self.H * A:] = self.obs_w
        opt = torch.optim.AdamW(self.net.parameters(), lr, weight_decay=1e-5)
        self.net.train()
        for it in range(iters):
            s = (torch.arange(bs, device=DEV) + it) % n_sids    # balance short (edge/step) and long episodes
            pos = starts[s] + torch.minimum((torch.rand(bs, device=DEV) * counts_t[s]).long(), counts_t[s] - 1)
            i = order[pos]
            r = rk[i].clone(); r[torch.rand(bs, device=DEV) < 0.1] = -1.0
            x0 = torch.randn_like(x1[i]); t = torch.rand(bs, device=DEV)
            xt = (1 - t[:, None]) * x0 + t[:, None] * x1[i]
            loss = (((self.net(xt, t, s0[i], r) - (x1[i] - x0)) ** 2) * w).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 10); opt.step()
            if it % 2000 == 0:
                log(f"    wam step {it:6d} | flow loss {loss.item():.4f} | {len(x1)} windows")
        self.net.eval()

    def reset(self, E):
        self.hist = []
        if self.zero_noise:
            self.noise = None
            return
        g = torch.Generator(device=DEV).manual_seed(K.SEED)
        self.noise = torch.randn(1, self.net.X, generator=g, device=DEV)   # fixed noise: deterministic labels

    def keep(self, idx):
        self.hist = [(c[idx], age) for c, age in self.hist]

    @torch.no_grad()
    def generate(self, obs):
        E = len(obs)
        s0 = (torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=DEV) - self.mean) / self.std
        x = (self.noise if self.noise is not None else torch.zeros(1, self.net.X, device=DEV)).expand(E, -1).clone()
        rc, ru = torch.full((E,), self.rank, device=DEV), torch.full((E,), -1.0, device=DEV)
        for k in range(self.steps):
            t = torch.full((E,), k / self.steps, device=DEV)
            vc, vu = self.net(x, t, s0, rc), self.net(x, t, s0, ru)
            x = x + (vu + self.guide * (vc - vu)) / self.steps
        acts = x[:, :self.H * A].reshape(E, self.H, A).clamp(-1, 1)
        fut = x[:, self.H * A:].reshape(E, self.H, self.D) * self.obs_sd + self.obs_mu
        if self.res_obs:
            fut = fut + torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=DEV)[:, None, :]
        return acts, fut

    def plan(self, obs):
        acts = self.generate(obs)[0]
        if self.ensemble <= 1:
            return acts[:, 0].cpu().numpy()
        # temporal ensembling: every stored chunk's prediction for *this* step, newer chunks weighted a little more
        self.hist = [(c, age + 1) for c, age in self.hist if age + 1 < self.H][-(self.ensemble - 1):] + [(acts, 0)]
        w = torch.tensor([np.exp(-self.ens_decay * age) for _, age in self.hist], device=DEV)
        a = sum(wi * c[:, age] for wi, (c, age) in zip(w, self.hist)) / w.sum()
        return a.clamp(-1, 1).cpu().numpy()


def train_student(O, Y, hidden=64, epochs=60, qat_epochs=0, dev="cpu", calib_n=4000):
    """The DAgger student (same layout as distill.train), optionally followed by quantization-aware fine-tuning that
    mimics export.quantize / Int8Actor: per-row int8 weights, per-layer int8 input activations (99.9th-pct scale)."""
    mean, std = O.mean(0), O.std(0) + 1e-3
    lin = [nn.Linear(O.shape[1], hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, Y.shape[1])]
    acts = [nn.functional.elu, nn.functional.elu, torch.tanh]
    x = torch.as_tensor((O - mean) / std, dtype=torch.float32, device=dev)
    y = torch.as_tensor(Y, dtype=torch.float32, device=dev)
    for m in lin:
        m.to(dev)
    params = [p for m in lin for p in m.parameters()]

    def fq(v, s):                                        # fake-quantise with a straight-through gradient
        q = torch.clamp(torch.round(v / s), -127, 127) * s
        return v + (q - v).detach()

    def fwd(z, qat=False, scales=None):
        for k, (m, f) in enumerate(zip(lin, acts)):
            if qat:
                z = fq(z, scales[k])
                ws = m.weight.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127.0
                z = f(z @ fq(m.weight, ws).T + m.bias)
            else:
                z = f(m(z))
        return z

    def act_scales():
        with torch.no_grad():
            z = x[torch.randperm(len(x), device=dev)[:calib_n]]
            out = []
            for m, f in zip(lin, acts):
                out.append(torch.clamp(torch.quantile(z.abs().flatten(), 0.999), min=1e-6) / 127.0)
                z = f(m(z))
            return out
    opt = torch.optim.Adam(params, 1e-3, weight_decay=1e-5)
    for ep in range(epochs + qat_epochs):
        qat = ep >= epochs
        if qat and ep == epochs:
            for g in opt.param_groups:
                g["lr"] = 2e-4
        scales = act_scales() if qat else None
        perm = torch.randperm(len(x), device=dev)
        for i in range(0, len(x), 512):
            idx = perm[i:i + 512]
            loss = ((fwd(x[idx], qat, scales) - y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    seq = nn.Sequential(lin[0], nn.ELU(), lin[1], nn.ELU(), lin[2], nn.Tanh()).cpu()
    return X.actor_from_torch(seq, mean, std), float(loss.detach())


def collect_mix(grid, eps, rnd, procs, teacher_eps, sids=None, cam_edge=False):
    sids = sids or K.SID
    """Mixed behaviour on every scenario plus extra demonstrations, keeping the scenario of each episode."""
    jobs = [(sid, grid, [K.SEED_OFF + 60000 + 10000 * rnd + 100 * k + j for j in range(eps)], "mix", None, "tdmpc", 0.0, cam_edge) for k, sid in enumerate(sids)]
    jobs += [(sid, grid, [K.SEED_OFF + 80000 + 10000 * rnd + 100 * k + j for j in range(teacher_eps)], "teacher", None, "tdmpc", 0.0, cam_edge) for k, sid in enumerate(sids)]
    with mp.get_context("spawn").Pool(min(procs, len(jobs))) as pool:
        outs = pool.map(W._collect, jobs)
    eps_out, n_fail = [], 0
    for sid, rows in outs:
        cur = {}
        for o, a, r, t, f, ep in rows:
            cur.setdefault(ep, []).append((o, a, r))
            n_fail += int(f)
        for ep, rr in cur.items():
            eps_out.append(dict(obs=np.asarray([x[0] for x in rr], np.float32), act=np.asarray([x[1] for x in rr], np.float32),
                                rew=np.asarray([x[2] for x in rr], np.float32), sid=sids.index(sid)))
    return eps_out, n_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--data-rounds", type=int, default=3)
    ap.add_argument("--eps", type=int, default=16, help="mixed-behaviour episodes per scenario per round")
    ap.add_argument("--teacher-eps", type=int, default=6, help="demonstration episodes per scenario per round")
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--fit-iters", type=int, default=20000)
    ap.add_argument("--refine-iters", type=int, default=4000)
    ap.add_argument("--dagger-iters", type=int, default=5)
    ap.add_argument("--dagger-eps", type=int, default=12)
    ap.add_argument("--rank", type=float, default=0.9)
    ap.add_argument("--guide", type=float, default=1.5)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--teacher-eval-n", type=int, default=10)
    ap.add_argument("--name", default="wam")
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--zero-noise", action="store_true")
    ap.add_argument("--spin-cost", type=float, default=0.0)
    ap.add_argument("--ensemble", type=int, default=0, help="temporal ensembling over the last K chunks (0 = off)")
    ap.add_argument("--student-hidden", type=int, default=64)
    ap.add_argument("--wam-hidden", type=int, default=512, help="WAM MLP width (768 recommended with --train-v2)")
    ap.add_argument("--res-obs", action="store_true", help="ResWAM: predict obs_{t+k} - obs_t normalized by delta std")
    ap.add_argument("--cam-edge", action="store_true", help="include 4-col camera visual edge strip (flags & 8)")
    ap.add_argument("--qat-epochs", type=int, default=0)
    ap.add_argument("--train-v2", action="store_true", help="also train on the benchmark-v2 train split (never held-out)")
    ap.add_argument("--robot", default="biped", choices=["biped", "biped_plus"])
    ap.add_argument("--sids", default="", help="train only on these scenarios, e.g. dock or dock,push (task arena brains)")
    a = ap.parse_args()
    K.seed_all()
    import os
    os.environ["GAZEMATE_ROBOT"] = K.ROBOT = a.robot
    sids = K.SID + ([s["id"] for s in K.SCENARIOS_V2 if s["split"] == "train"] if a.train_v2 else [])
    if a.sids:
        sids = a.sids.split(",")
    base = sids if a.sids else K.SID                       # what the student is scored on
    tag = "grid" if a.grid else "beam"
    CK.mkdir(parents=True, exist_ok=True); FW.mkdir(parents=True, exist_ok=True)
    t0, rng = time.time(), np.random.default_rng(0)
    log = lambda s: print(f"[{a.name}/{tag} {time.time() - t0:5.0f}s] {s}", flush=True)
    D = K.make_env(sids[0], a.grid, cam_edge=a.cam_edge).observation_space.shape[0]

    data = Episodes()
    for rnd in range(a.data_rounds):
        eps, nf = collect_mix(a.grid, a.eps, rnd, a.procs, a.teacher_eps, sids, cam_edge=a.cam_edge)
        data.eps += eps
        log(f"data round {rnd}: +{len(eps)} episodes ({sum(len(e['obs']) for e in eps)} steps, {nf} failure steps)")
    wam = WAM(D, H=a.horizon, rank=a.rank, guide=a.guide, film=a.film, zero_noise=a.zero_noise, spin_cost=a.spin_cost,
              ensemble=a.ensemble, hidden=a.wam_hidden, res_obs=a.res_obs)
    wam.fit(data, a.fit_iters, log)

    O, Y, d, summ = gather(wam, None, a.grid, a.dagger_eps, 0, sids=sids, cam_edge=a.cam_edge)
    log(f"dagger 0 (WAM drives): {len(O)} labelled states; {summ}")
    npz = CK / f"{a.name}_{tag}.npz"
    for it in range(1, a.dagger_iters + 1):
        last = it == a.dagger_iters
        actor, loss = train_student(O, Y, a.student_hidden, qat_epochs=a.qat_epochs if last else 0)
        save_actor(actor, npz)
        log(f"dagger {it}: student trained on {len(O)} states, loss {loss:.4f}")
        data.add_dict(d, None)
        wam.fit(data, a.refine_iters, log)
        if it < a.dagger_iters:
            O2, Y2, d, summ = gather(wam, actor, a.grid, a.dagger_eps, it, sids=sids, cam_edge=a.cam_edge)
            log(f"dagger {it} (student drives): +{len(O2)} states; {summ}")
            O, Y = np.concatenate([O, O2]), np.concatenate([Y, Y2])
    torch.save(dict(net=wam.net.state_dict(), mean=wam.mean.cpu(), std=wam.std.cpu(), obs_mu=wam.obs_mu.cpu(),
                    obs_sd=wam.obs_sd.cpu(), res_obs=a.res_obs, hidden=a.wam_hidden, cam_edge=a.cam_edge, H=a.horizon),
               CK / f"{a.name}_model_{tag}.pt")

    q = X.quantize(actor, O[rng.choice(len(O), min(4000, len(O)), replace=False)])
    h = X.write_header(q, FW / f"policy_{a.name}_{tag}.h", "policy", note=f"world-action model teacher -> DAgger student, {tag} sensor")
    X.write_brain(q, FW / f"brain_{a.name}_{tag}.gmb", name=f"{a.name}_{tag}", grid=a.grid, cam_edge=a.cam_edge,
                  arena=any(x in ("dock", "pushbox", "follow", "dodge", "dock8", "pushbox8", "follow8", "dodge8", "patrol_dock", "seek_box", "seek_ball", "line", "dock_dim", "seek_dim") for x in (sids or [])),
                  arena8=any(K.SCN[x].get("task") in ("patrol_dock", "seek_box", "seek_ball", "line") or (K.SCN[x].get("world_params") or {}).get("arena8")
                             for x in (sids or [])))   # upload over Wi-Fi
    fp = K.evaluate(lambda o: X.fp32_forward(actor, o), a.grid, a.eval_n, sids=base, cam_edge=a.cam_edge)
    i8 = K.evaluate(X.Int8Actor(q), a.grid, a.eval_n, sids=base, cam_edge=a.cam_edge)
    rep = dict(method=a.name, sensor=tag, cam_edge=a.cam_edge, res_obs=a.res_obs, wam_hidden=a.wam_hidden,
               sids=base, robot=a.robot, cost=X.cost(actor), c_parity=X.c_parity(q, h, O[:300]),
               fp32={k: v["headline"] for k, v in fp.items()}, int8={k: v["headline"] for k, v in i8.items()},
               score_fp32=K.score(fp), score_int8=K.score(i8))
    log(f"student scores: fp32 {rep['score_fp32']}, int8 {rep['score_int8']}; scoring the WAM teacher")
    if a.teacher_eval_n > 0:
        te = K.evaluate(PlannerPolicy(wam), a.grid, a.teacher_eval_n, sids=base, cam_edge=a.cam_edge)
        rep.update(teacher={k: v["headline"] for k, v in te.items()}, teacher_score=K.score(te), teacher_eval_n=a.teacher_eval_n)
    if a.train_v2 and not a.sids:
        tv = K.evaluate(X.Int8Actor(q), a.grid, a.eval_n, sids=sids[len(K.SID):], cam_edge=a.cam_edge)
        rep["int8_train_v2"] = {k: v["headline"] for k, v in tv.items()}
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    (CK / f"{a.name}_{tag}.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps(rep, indent=1, default=int))


if __name__ == "__main__":
    main()
