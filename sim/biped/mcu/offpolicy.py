"""Modern off-policy RL for the on-robot actor: FastTD3-, FastSAC/FlashSAC- and CrossQ-style learners.

The actor that ships to the ESP32 is the same small MLP (64x64, ELU, tanh) as every other method; the critics are
large and stay in training only. Many parallel simulated robots feed one GPU learner (the "fast" recipe):
    td3     FastTD3-style (Seo et al. 2025): clipped double-Q, n-step returns, large batches, mixed exploration noise
    sac     FastSAC / FlashSAC-style (2025-26): entropy-regularised, auto-tuned temperature, LayerNorm critics, n-step
    crossq  CrossQ (Bhatt et al. 2024): batch-normalised critics, no target networks, joint current/next batches

    python sim/biped/mcu/offpolicy.py --algo sac --grid --steps 600000 --envs 8
Writes checkpoints/mcu/<algo>_<sensor>.npz, firmware/policies/policy_<algo>_<sensor>.h and a json report.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402
import export as X  # noqa: E402
from distill import save_actor  # noqa: E402

ROOT = HERE.parents[2]
CK, FW = ROOT / "checkpoints" / "mcu", ROOT / "firmware" / "policies"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Actor(nn.Module):
    """Deployable: obs -> (normalise) -> 64 ELU -> 64 ELU -> mean (tanh) [+ log_std head for SAC]."""
    def __init__(self, D, A, h=64, stochastic=False):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(D, h), nn.ELU(), nn.Linear(h, h), nn.ELU())
        self.mu = nn.Linear(h, A)
        self.ls = nn.Linear(h, A) if stochastic else None
        self.register_buffer("om", torch.zeros(D)); self.register_buffer("os", torch.ones(D))

    def forward(self, o, sample=False):
        x = self.body((o - self.om) / self.os)
        mu = self.mu(x)
        if not sample or self.ls is None:
            return torch.tanh(mu), None
        ls = self.ls(x).clamp(-5, 1)
        u = mu + ls.exp() * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.919).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp

    def export(self):
        L = [(self.body[0].weight, self.body[0].bias, "elu"), (self.body[2].weight, self.body[2].bias, "elu"), (self.mu.weight, self.mu.bias, "tanh")]
        return dict(layers=[(W.detach().cpu().numpy(), b.detach().cpu().numpy(), act) for W, b, act in L],
                    mean=self.om.cpu().numpy(), std=self.os.cpu().numpy())


def critic(D, A, h=512, norm="ln"):
    N = (lambda n: nn.LayerNorm(n)) if norm == "ln" else (lambda n: nn.BatchNorm1d(n, momentum=0.01))
    return nn.Sequential(nn.Linear(D + A, h), N(h), nn.ReLU(), nn.Linear(h, h), N(h), nn.ReLU(), nn.Linear(h, h // 2), N(h // 2), nn.ReLU(), nn.Linear(h // 2, 1))


class Replay:
    def __init__(self, D, A, cap=2_000_000):
        self.o = torch.zeros(cap, D, device=DEV); self.a = torch.zeros(cap, A, device=DEV)
        self.r = torch.zeros(cap, device=DEV); self.o2 = torch.zeros(cap, D, device=DEV)
        self.d = torch.zeros(cap, device=DEV); self.g = torch.zeros(cap, device=DEV)
        self.n, self.cap, self.i = 0, cap, 0

    def add(self, o, a, r, o2, d, g):
        k = len(o)
        idx = (torch.arange(k, device=DEV) + self.i) % self.cap
        for buf, x in ((self.o, o), (self.a, a), (self.r, r), (self.o2, o2), (self.d, d), (self.g, g)):
            buf[idx] = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)
        self.i = (self.i + k) % self.cap
        self.n = min(self.n + k, self.cap)

    def sample(self, B):
        j = torch.randint(0, self.n, (B,), device=DEV)
        return self.o[j], self.a[j], self.r[j], self.o2[j], self.d[j], self.g[j]


class NStep:
    """Per-env n-step return accumulator: emits (o_t, a_t, sum gamma^k r, o_{t+n}, done, gamma^n)."""
    def __init__(self, E, n, gamma):
        self.E, self.n, self.gamma = E, n, gamma
        self.q = [[] for _ in range(E)]

    def push(self, o, a, r, o2, done, trunc):
        out = []
        for e in range(self.E):
            self.q[e].append((o[e], a[e], r[e]))
            end = done[e] or trunc[e]
            while len(self.q[e]) >= self.n or (end and self.q[e]):
                R, g = 0.0, 1.0
                for (_, _, rr) in self.q[e][: self.n]:
                    R += g * rr; g *= self.gamma
                o0, a0, _ = self.q[e][0]
                out.append((o0, a0, R, o2[e], float(done[e] and len(self.q[e]) <= self.n), g))
                self.q[e].pop(0)
                if not end:
                    break
            if end:
                self.q[e] = []
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["td3", "sac", "crossq"])
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--steps", type=int, default=600_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--nstep", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=20_000, help="random-action env steps before the actor drives")
    ap.add_argument("--learn-start", type=int, default=10_000)
    a = ap.parse_args()
    tag = "grid" if a.grid else "beam"
    CK.mkdir(parents=True, exist_ok=True); FW.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0); rng = np.random.default_rng(0)
    venv = make_vec_env(K.MixEnv, n_envs=a.envs, vec_env_cls=SubprocVecEnv, seed=0, env_kwargs=dict(grid=a.grid))
    D, A = venv.observation_space.shape[0], venv.action_space.shape[0]
    actor = Actor(D, A, stochastic=a.algo == "sac").to(DEV)
    norm = "bn" if a.algo == "crossq" else "ln"
    q1, q2 = critic(D, A, norm=norm).to(DEV), critic(D, A, norm=norm).to(DEV)
    q1t, q2t = (copy.deepcopy(q1), copy.deepcopy(q2)) if a.algo != "crossq" else (None, None)
    actor_t = copy.deepcopy(actor) if a.algo == "td3" else None
    opt_a = torch.optim.Adam(actor.parameters(), 3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), 3e-4)
    log_alpha = torch.tensor(np.log(0.1), device=DEV, requires_grad=True)
    opt_al = torch.optim.Adam([log_alpha], 3e-4)
    rb, ns = Replay(D, A), NStep(a.envs, a.nstep, a.gamma)
    obs = venv.reset()
    o_sum, o_sq, o_n = np.zeros(D), np.zeros(D), 0
    sig = rng.uniform(0.05, 0.4, a.envs)                      # FastTD3: per-env exploration noise scales
    t0, steps, it, ep_ret, rets = time.time(), 0, 0, np.zeros(a.envs), []
    while steps < a.steps:
        o_sum += obs.sum(0); o_sq += (obs ** 2).sum(0); o_n += len(obs)
        if o_n < 20_000:                                     # freeze the normaliser early (it becomes part of the actor)
            m = o_sum / o_n; actor.om.copy_(torch.as_tensor(m, device=DEV)); actor.os.copy_(torch.as_tensor(np.sqrt(np.maximum(o_sq / o_n - m ** 2, 1e-4)) + 1e-2, device=DEV))
        with torch.no_grad():
            ot = torch.as_tensor(obs, dtype=torch.float32, device=DEV)
            if steps < a.warmup:
                act = rng.uniform(-1, 1, (a.envs, A)) * 0.5   # warm-up around the plain gait
            elif a.algo == "sac":
                act = actor(ot, sample=True)[0].cpu().numpy()
            else:
                act = np.clip(actor(ot)[0].cpu().numpy() + sig[:, None] * rng.normal(size=(a.envs, A)), -1, 1)
        obs2, r, done, infos = venv.step(act)
        trunc = np.array([i.get("TimeLimit.truncated", False) for i in infos])
        real_next = obs2.copy()
        for e, i in enumerate(infos):
            if done[e] and "terminal_observation" in i:
                real_next[e] = i["terminal_observation"]
        term = done & ~trunc
        for (o0, a0, R, o2, d, g) in ns.push(obs, act, r, real_next, term, trunc):
            rb.add([o0], [a0], [R], [o2], [d], [g])
        ep_ret += r
        for e in range(a.envs):
            if done[e]:
                rets.append(ep_ret[e]); ep_ret[e] = 0
        obs = obs2
        steps += a.envs
        if rb.n < a.learn_start:
            continue
        for _ in range(2):                                    # update-to-data ratio ~2 per env step batch
            o, ac, R, o2, d, g = rb.sample(a.batch)
            with torch.no_grad():
                if a.algo == "td3":
                    a2 = (actor_t(o2)[0] + (0.2 * torch.randn_like(ac)).clamp(-0.5, 0.5)).clamp(-1, 1)
                    qn = torch.minimum(q1t(torch.cat([o2, a2], -1)), q2t(torch.cat([o2, a2], -1))).squeeze(-1)
                elif a.algo == "sac":
                    a2, lp2 = actor(o2, sample=True)
                    qn = torch.minimum(q1t(torch.cat([o2, a2], -1)), q2t(torch.cat([o2, a2], -1))).squeeze(-1) - log_alpha.exp() * lp2
                if a.algo != "crossq":
                    y = R + g * (1 - d) * qn
            if a.algo == "crossq":                           # joint batch through BN critics, no target networks
                with torch.no_grad():
                    a2, _ = actor(o2)
                q1.train(); q2.train()
                both1 = q1(torch.cat([torch.cat([o, ac], -1), torch.cat([o2, a2], -1)], 0)).squeeze(-1)
                both2 = q2(torch.cat([torch.cat([o, ac], -1), torch.cat([o2, a2], -1)], 0)).squeeze(-1)
                c1, n1 = both1.chunk(2); c2, n2 = both2.chunk(2)
                y = (R + g * (1 - d) * torch.minimum(n1, n2)).detach()
                lq = F.mse_loss(c1, y) + F.mse_loss(c2, y)
            else:
                lq = F.mse_loss(q1(torch.cat([o, ac], -1)).squeeze(-1), y) + F.mse_loss(q2(torch.cat([o, ac], -1)).squeeze(-1), y)
            opt_q.zero_grad(set_to_none=True); lq.backward(); opt_q.step()
            it += 1
            if it % 2 == 0:                                   # delayed actor update
                if a.algo == "crossq":
                    q1.eval(); q2.eval()
                if a.algo == "sac":
                    an, lp = actor(o, sample=True)
                    la = (log_alpha.exp().detach() * lp - torch.minimum(q1(torch.cat([o, an], -1)), q2(torch.cat([o, an], -1))).squeeze(-1)).mean()
                    lal = -(log_alpha * (lp.detach() - A).mean()).mean()        # target entropy -A
                    opt_al.zero_grad(set_to_none=True); lal.backward(); opt_al.step()
                else:
                    an, _ = actor(o)
                    la = -q1(torch.cat([o, an], -1)).mean()
                opt_a.zero_grad(set_to_none=True); la.backward(); opt_a.step()
                with torch.no_grad():
                    for net, tgt in ((q1, q1t), (q2, q2t), (actor, actor_t)):
                        if tgt is not None:
                            for p, pt in zip(net.parameters(), tgt.parameters()):
                                pt.lerp_(p, 0.005)
        if steps % (a.envs * 2500) < a.envs:
            print(f"{a.algo} {steps:>8d} steps | episode return {np.mean(rets[-50:]) if rets else float('nan'):7.2f} | buffer {rb.n} | {time.time() - t0:.0f} s", flush=True)
    venv.close()
    actor = actor.cpu().eval()
    chain = actor.export()
    save_actor(chain, CK / f"{a.algo}_{tag}.npz")
    calib = rb.o[torch.randint(0, rb.n, (min(4000, rb.n),), device=DEV)].cpu().numpy()
    q8 = X.quantize(chain, calib)
    h = X.write_header(q8, FW / f"policy_{a.algo}_{tag}.h", "policy", note=f"{a.algo} actor, {tag} sensor")
    with torch.no_grad():
        ref = actor(torch.as_tensor(calib[:200]))[0].numpy()
    i8 = X.Int8Actor(q8)
    fp = K.evaluate(lambda o: X.fp32_forward(chain, o), a.grid, a.eval_n)
    qq = K.evaluate(i8, a.grid, a.eval_n)
    rep = dict(method=a.algo, sensor=tag, steps=a.steps, cost=X.cost(chain), c_parity=X.c_parity(q8, h, calib[:300]),
               chain_vs_torch=float(np.abs(np.stack([X.fp32_forward(chain, x) for x in calib[:200]]) - ref).max()),
               fp32={k: v["headline"] for k, v in fp.items()}, int8={k: v["headline"] for k, v in qq.items()},
               score_fp32=K.score(fp), score_int8=K.score(qq), minutes=round((time.time() - t0) / 60, 1))
    (CK / f"{a.algo}_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
