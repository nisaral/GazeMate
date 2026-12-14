"""World-model-trained actors that run on the ESP32: Dreamer-lite, TD-MPC2-lite and JEPA-lite.

All three learn a world model of the robot from its own sensor vector (obs_mode="mcu", the 8x8 grid optional) and
residual actions, then train a small actor *inside the model* (imagination), then collect fresh data with that actor
and repeat (Dyna-style rounds, so the model learns where the actor actually goes and can't be exploited for long).
Only the deployable part ships to the chip, as int8:
    Dreamer-lite  encoder MLP + GRU(64) + posterior + actor MLP  (has memory on the chip)
    TD-MPC2-lite  encoder MLP -> SimNorm latent -> policy-prior MLP (no planning on the chip)
    JEPA-lite     encoder MLP -> actor MLP (latent trained by self-supervised prediction, actor in latent imagination)

    python sim/biped/mcu/wm_actor.py --method tdmpc --grid --rounds 4
Writes checkpoints/mcu/<method>_<sensor>.pt, firmware/policies/policy_<method>_<sensor>.h (chain models), json report.
"""
import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402
import export as X  # noqa: E402

ROOT = HERE.parents[2]
CK, FW = ROOT / "checkpoints" / "mcu", ROOT / "firmware" / "policies"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
A = 4


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def simnorm(x, g=8):
    return F.softmax(x.reshape(*x.shape[:-1], -1, g), -1).reshape(x.shape)


class TanhGauss(nn.Module):
    """Actor head: mean through tanh at deployment; Gaussian + tanh squash for training."""
    def __init__(self, inp, h=64):
        super().__init__()
        self.net = mlp(inp, h, 2 * A)

    def forward(self, x, sample=True):
        mu, ls = self.net(x).chunk(2, -1)
        if not sample:
            return torch.tanh(mu), None
        std = torch.exp(ls.clamp(-4, 0.5))
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - ls.clamp(-4, 0.5) - 0.919).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp


# ----------------------------------------------------------------- data collection
def _collect(args):
    sid, grid, seeds, mode, actor_state, method, noise = args[:7]
    cam_edge = args[7] if len(args) > 7 else False
    torch.set_num_threads(1)
    import common as K2
    env = K2.make_env(sid, grid, cam_edge=cam_edge)
    rng = np.random.default_rng(seeds[0])
    pol = None
    if actor_state is not None:
        pol = build(method, env.observation_space.shape[0])
        pol.load_state_dict(actor_state)
        pol.eval()
    rows = []
    for ep, sd in enumerate(seeds):
        obs, info = env.reset(seed=int(sd))
        teacher = K2.OracleResidual(env.task, seed=int(sd))
        teacher.reset(info)
        beh = mode if mode != "mix" else rng.choice(["teacher", "explore", "zero", "actor" if pol is not None else "explore"],
                                                    p=[0.3, 0.25, 0.1, 0.35])
        st, hold, a_ex = None, 0, np.zeros(A, np.float32)
        if pol is not None:
            st = pol.init_state()
        done = False
        while not done:
            if beh == "teacher":
                a = teacher(obs, info)
            elif beh == "zero":
                a = np.zeros(A, np.float32)
            elif beh == "actor":
                a, st = pol.act(obs, st)
                a = np.clip(a + noise * rng.normal(size=A), -1, 1)
            else:
                if hold <= 0:
                    a_ex = np.array([rng.uniform(-1, 0.3), rng.uniform(-1, 1), rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)], np.float32)
                    hold = int(rng.integers(5, 20))
                hold -= 1
                a = a_ex
            o2, r, term, trunc, info = env.step(a)
            rows.append((obs, np.asarray(a, np.float32), r, term, info["fell_off"] or info["tipped"], ep))
            if beh == "teacher" or beh == "explore":
                pass
            obs = o2
            done = term or trunc
    return sid, rows


def collect(grid, eps, rnd, actor_state, method, procs, noise=0.2):
    mode = "mix"
    jobs = [(sid, grid, [50000 + 10000 * rnd + 100 * k + j for j in range(eps)], mode, actor_state, method, noise) for k, sid in enumerate(K.SID)]
    with mp.get_context("spawn").Pool(min(procs, len(jobs))) as pool:
        outs = pool.map(_collect, jobs)
    O, Aa, R, T, Fl, E = [], [], [], [], [], []
    off = 0
    for sid, rows in outs:
        for o, a, r, t, f, ep in rows:
            O.append(o); Aa.append(a); R.append(r); T.append(t); Fl.append(f); E.append(ep + off)
        off += 10_000
    return dict(obs=np.asarray(O, np.float32), act=np.asarray(Aa, np.float32), rew=np.asarray(R, np.float32),
                term=np.asarray(T, np.float32), fail=np.asarray(Fl, np.float32), ep=np.asarray(E) + 1_000_000 * rnd)


class Buffer:
    def __init__(self):
        self.d = None

    def add(self, d):
        self.d = d if self.d is None else {k: np.concatenate([self.d[k], d[k]]) for k in d}
        ep = self.d["ep"]
        self.starts = np.r_[0, np.where(np.diff(ep) != 0)[0] + 1]
        self.ends = np.r_[self.starts[1:], len(ep)]
        self.t = {k: torch.as_tensor(v, device=DEV) for k, v in self.d.items() if k != "ep"}
        self.mean = torch.as_tensor(self.d["obs"].mean(0), device=DEV)
        self.std = torch.as_tensor(self.d["obs"].std(0) + 1e-2, device=DEV)

    def batch(self, B, L, rng):
        ok = np.where((self.ends - self.starts) >= L)[0]
        lens = (self.ends - self.starts)[ok] - L + 1
        pick = rng.choice(ok, B, p=lens / lens.sum())
        off = np.array([rng.integers(0, self.ends[i] - self.starts[i] - L + 1) for i in pick]) + self.starts[pick]
        ix = torch.as_tensor(off[:, None] + np.arange(L)[None], device=DEV)
        return {k: v[ix] for k, v in self.t.items()}


# ----------------------------------------------------------------- models
class Base(nn.Module):
    def set_norm(self, mean, std):
        dev = next(self.parameters()).device
        self.register_buffer("om", mean.clone().float().to(dev)); self.register_buffer("os", std.clone().float().to(dev))

    def n(self, o):
        return (o - self.om) / self.os

    def init_state(self):
        return None


class TDMPC(Base):
    def __init__(self, D, Z=64):
        super().__init__()
        self.enc = mlp(D, 128, Z)
        self.dyn = mlp(Z + A, 128, Z)
        self.rew = mlp(Z + A, 128, 1)
        self.fail = mlp(Z + A, 128, 1)
        self.q1, self.q2 = mlp(Z + A, 128, 1), mlp(Z + A, 128, 1)
        self.pi = TanhGauss(Z)

    def z(self, o):
        return simnorm(self.enc(self.n(o)))

    def model_loss(self, b, tgt):
        o, a = b["obs"], b["act"]
        z = self.z(o[:, 0])
        with torch.no_grad():
            zt = tgt.z(o)
        L = 0
        for k in range(o.shape[1] - 1):
            za = torch.cat([z, a[:, k]], -1)
            L = L + 0.7 ** k * (F.mse_loss(self.rew(za).squeeze(-1), b["rew"][:, k]) +
                                F.binary_cross_entropy_with_logits(self.fail(za).squeeze(-1), b["fail"][:, k], pos_weight=torch.tensor(10.0, device=DEV)))
            z = simnorm(self.dyn(za))
            L = L + 0.7 ** k * 20 * F.mse_loss(z, zt[:, k + 1])
        # TD for Q with the current policy at the next state (min of two target Qs)
        zc, zn = self.z(o[:, :-1]).detach(), zt[:, 1:]
        with torch.no_grad():
            an, _ = self.pi(zn)
            qn = torch.minimum(tgt.q1(torch.cat([zn, an], -1)), tgt.q2(torch.cat([zn, an], -1))).squeeze(-1)
            y = b["rew"][:, :-1] - 10 * b["fail"][:, :-1] + 0.97 * (1 - b["term"][:, :-1]) * qn
        za = torch.cat([zc, a[:, :-1]], -1)
        L = L + F.mse_loss(self.q1(za).squeeze(-1), y) + F.mse_loss(self.q2(za).squeeze(-1), y)
        return L

    def actor_loss(self, b):
        z = self.z(b["obs"].reshape(-1, b["obs"].shape[-1])).detach()
        a, logp = self.pi(z)
        q = torch.minimum(self.q1(torch.cat([z, a], -1)), self.q2(torch.cat([z, a], -1))).squeeze(-1)
        return (0.01 * logp - q).mean()

    def model_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("pi.")]

    @torch.no_grad()
    def act(self, o, st):
        a, _ = self.pi(self.z(torch.as_tensor(o, device=self.om.device)[None]), sample=False)
        return a[0].cpu().numpy(), st

    def chain(self):
        """Deployable layers: normalised obs -> enc (SimNorm) -> policy mean -> tanh."""
        L = layers_of(self.enc, last="simnorm8") + layers_of(self.pi.net, last="none")
        W, b, _ = L[-1]
        L[-1] = (W[:A], b[:A], "tanh")                    # keep the mean half of the head
        return dict(layers=L, mean=self.om.cpu().numpy(), std=self.os.cpu().numpy())


class JEPA(Base):
    """sigma=True: Sigma-LeWM-style (arXiv 2611.12732) auxiliary objectives on top of the forward predictor:
    inverse dynamics (s_t, s_t+1) -> a_t and backward dynamics (s_t+1, a_t) -> s_t, for a more structured latent."""
    def __init__(self, D, Z=64, sigma=False):
        super().__init__()
        self.sigma = sigma
        if sigma:
            self.inv = mlp(2 * Z, 128, A)
            self.back = mlp(Z + A, 128, Z)
        self.enc = mlp(D, 128, Z)
        self.pred = mlp(Z + A, 128, Z)
        self.rew = mlp(Z + A, 128, 1)
        self.fail = mlp(Z + A, 128, 1)
        self.v = mlp(Z, 128, 1)
        self.pi = TanhGauss(Z)

    def s(self, o):
        return self.enc(self.n(o))

    def step(self, s, a):
        return s + self.pred(torch.cat([s, a], -1))

    def model_loss(self, b, tgt):
        o, a = b["obs"], b["act"]
        s_all = self.s(o)
        with torch.no_grad():
            tg = tgt.s(o)
        s, L, preds = s_all[:, 0], 0, []
        for k in range(o.shape[1] - 1):
            preds.append(s)
            s = self.step(s, a[:, k])
            L = L + (1 - F.cosine_similarity(s, tg[:, k + 1], dim=-1)).mean()
        x = s_all.reshape(-1, s_all.shape[-1]); x = x - x.mean(0)
        L = L + 25 * F.relu(1 - torch.sqrt(x.var(0) + 1e-4)).mean()
        cov = (x.T @ x) / (len(x) - 1)
        L = L + 0.04 * (cov - torch.diag(torch.diag(cov))).pow(2).sum() / x.shape[1]
        if self.sigma:                                    # inverse + backward dynamics on encoded latents
            sc, sn = s_all[:, :-1], s_all[:, 1:]
            L = L + F.mse_loss(torch.tanh(self.inv(torch.cat([sc, sn], -1))), a[:, :-1])
            L = L + (1 - F.cosine_similarity(self.back(torch.cat([sn, a[:, :-1]], -1)), tg[:, :-1], dim=-1)).mean()
        P = torch.stack(preds, 1).detach()
        za = torch.cat([P, a[:, :-1]], -1)
        L = L + F.mse_loss(self.rew(za).squeeze(-1), b["rew"][:, :-1])
        L = L + F.binary_cross_entropy_with_logits(self.fail(za).squeeze(-1), b["fail"][:, :-1], pos_weight=torch.tensor(10.0, device=DEV))
        return L

    def imagine_loss(self, b, H=12, gamma=0.97, lam=0.95, slow_v=None):
        s = self.s(b["obs"].reshape(-1, b["obs"].shape[-1])).detach()
        rews, vals, logps = [], [], []
        for k in range(H):
            a, logp = self.pi(s)
            sa = torch.cat([s, a], -1)
            rews.append(self.rew(sa).squeeze(-1) - 10 * torch.sigmoid(self.fail(sa).squeeze(-1)))
            logps.append(logp)
            s = self.step(s, a)
            vals.append((slow_v or self.v)(s).squeeze(-1))
        ret, g = [], vals[-1]
        for k in reversed(range(H)):
            g = rews[k] + gamma * ((1 - lam) * vals[k] + lam * g)
            ret.append(g)
        ret = torch.stack(ret[::-1], 1)
        actor = -(ret.mean()) + 0.01 * torch.stack(logps, 1).mean()
        return actor, ret.detach()

    def model_params(self):
        return [p for n, p in self.named_parameters() if not (n.startswith("pi.") or n.startswith("v."))]

    @torch.no_grad()
    def act(self, o, st):
        a, _ = self.pi(self.s(torch.as_tensor(o, device=self.om.device)[None]), sample=False)
        return a[0].cpu().numpy(), st

    def chain(self):
        L = layers_of(self.enc, last="none") + layers_of(self.pi.net, last="none")
        W, b, _ = L[-1]
        L[-1] = (W[:A], b[:A], "tanh")
        return dict(layers=L, mean=self.om.cpu().numpy(), std=self.os.cpu().numpy())


class Dreamer(Base):
    """RSSM with a 64-unit GRU and 8x8 categorical latent; actor/critic on [h, z]."""
    def __init__(self, D, H=64, G=8, C=8):
        super().__init__()
        self.H, self.G, self.C, self.S = H, G, C, G * C
        self.enc = mlp(D, 128, 64)
        self.img_in = nn.Sequential(nn.Linear(self.S + A, H), nn.ELU())
        self.gru = nn.GRUCell(H, H)
        self.prior = mlp(H, 128, self.S, 1)
        self.post = mlp(H + 64, 128, self.S, 1)
        self.dec = mlp(H + self.S, 128, D)
        self.rew = mlp(H + self.S, 128, 1)
        self.fail = mlp(H + self.S, 128, 1)
        self.cont = mlp(H + self.S, 128, 1)
        self.v = mlp(H + self.S, 128, 1)
        self.pi = TanhGauss(H + self.S)

    def _probs(self, logits):
        p = F.softmax(logits.reshape(*logits.shape[:-1], self.G, self.C), -1)
        return 0.99 * p + 0.01 / self.C

    def _sample(self, p, mode=False):
        idx = p.argmax(-1) if mode else torch.multinomial(p.reshape(-1, self.C), 1).reshape(p.shape[:-1])
        oh = F.one_hot(idx, self.C).float()
        return (oh + p - p.detach()).reshape(*p.shape[:-2], self.S)

    def init_state(self):
        return (torch.zeros(1, self.H, device=self.om.device), torch.zeros(1, self.S, device=self.om.device),
                torch.zeros(1, A, device=self.om.device))

    def obs_step(self, h, z, a, o, mode=False):
        h = self.gru(self.img_in(torch.cat([z, a], -1)), h)
        prior = self._probs(self.prior(h))
        post = self._probs(self.post(torch.cat([h, self.enc(self.n(o))], -1)))
        return h, self._sample(post, mode), prior, post

    def model_loss(self, b, tgt=None):
        o, a = b["obs"], b["act"]
        B, L = a.shape[:2]
        h, z = torch.zeros(B, self.H, device=DEV), torch.zeros(B, self.S, device=DEV)
        ap = torch.zeros(B, A, device=DEV)
        loss, feats = 0, []
        for t in range(L):
            h, z, prior, post = self.obs_step(h, z, ap, o[:, t])
            lq, lp = torch.log(post), torch.log(prior)
            kd = (post.detach() * (lq.detach() - lp)).sum((-1, -2))
            kr = (post * (lq - lp.detach())).sum((-1, -2))
            loss = loss + 0.5 * torch.clamp(kd, min=1.0).mean() + 0.1 * torch.clamp(kr, min=1.0).mean()
            feats.append(torch.cat([h, z], -1))
            ap = a[:, t]
        f = torch.stack(feats, 1)
        loss = loss / L + F.mse_loss(self.dec(f), self.n(o)) + F.mse_loss(self.rew(f[:, :-1]).squeeze(-1), b["rew"][:, :-1])
        loss = loss + F.binary_cross_entropy_with_logits(self.fail(f[:, :-1]).squeeze(-1), b["fail"][:, :-1], pos_weight=torch.tensor(10.0, device=DEV))
        loss = loss + F.binary_cross_entropy_with_logits(self.cont(f).squeeze(-1), 1 - b["term"])
        self._starts = (h.detach(), z.detach())
        return loss

    def imagine_loss(self, b, H=12, gamma=0.97, lam=0.95, slow_v=None):
        h, z = self._starts
        rews, vals, logps, conts = [], [], [], []
        for k in range(H):
            f = torch.cat([h, z], -1)
            a, logp = self.pi(f)
            h = self.gru(self.img_in(torch.cat([z, a], -1)), h)
            z = self._sample(self._probs(self.prior(h)))
            f2 = torch.cat([h, z], -1)
            rews.append(self.rew(f2).squeeze(-1) - 10 * torch.sigmoid(self.fail(f2).squeeze(-1)))
            conts.append(torch.sigmoid(self.cont(f2).squeeze(-1)))
            vals.append((slow_v or self.v)(f2).squeeze(-1))
            logps.append(logp)
        ret, g = [], vals[-1]
        for k in reversed(range(H)):
            g = rews[k] + gamma * conts[k] * ((1 - lam) * vals[k] + lam * g)
            ret.append(g)
        ret = torch.stack(ret[::-1], 1)
        return -(ret.mean()) + 0.01 * torch.stack(logps, 1).mean(), ret.detach()

    def model_params(self):
        return [p for n, p in self.named_parameters() if not (n.startswith("pi.") or n.startswith("v."))]

    @torch.no_grad()
    def act(self, o, st):
        h, z, ap = st if st is not None else self.init_state()
        h, z, _, _ = self.obs_step(h, z, ap, torch.as_tensor(o, device=self.om.device)[None], mode=True)
        a, _ = self.pi(torch.cat([h, z], -1), sample=False)
        return a[0].cpu().numpy(), (h, z, a)


def layers_of(seq, last="none"):
    L, pending = [], None
    for m in seq:
        if isinstance(m, nn.Linear):
            if pending is not None:
                L.append((pending[0], pending[1], "none"))
            pending = (m.weight.detach().cpu().numpy().astype(np.float32), m.bias.detach().cpu().numpy().astype(np.float32))
        elif isinstance(m, nn.ELU) and pending is not None:
            L.append((pending[0], pending[1], "elu")); pending = None
    if pending is not None:
        L.append((pending[0], pending[1], last))
    return L


def build(method, D):
    m = TDMPC(D) if method == "tdmpc" else Dreamer(D) if method == "dreamer" else JEPA(D, sigma=method == "jepa_sigma")
    m.set_norm(torch.zeros(D), torch.ones(D))            # real values are set from the data before training
    return m


# ----------------------------------------------------------------- training loop
def train_round(model, buf, method, model_steps, actor_steps, rng, log):
    model.set_norm(buf.mean, buf.std)
    tgt = copy.deepcopy(model).requires_grad_(False) if method in ("tdmpc", "jepa", "jepa_sigma") else None
    opt_m = torch.optim.AdamW(model.model_params(), 3e-4, weight_decay=1e-5)
    opt_a = torch.optim.Adam(model.pi.parameters(), 1e-4)
    opt_v = torch.optim.Adam(model.v.parameters(), 3e-4) if hasattr(model, "v") else None
    slow_v = copy.deepcopy(model.v).requires_grad_(False) if hasattr(model, "v") else None
    for it in range(model_steps + actor_steps):
        b = buf.batch(64, 16, rng)
        lm = model.model_loss(b, tgt)
        opt_m.zero_grad(set_to_none=True); lm.backward(); nn.utils.clip_grad_norm_(model.model_params(), 100); opt_m.step()
        if tgt is not None:
            with torch.no_grad():
                for p, q in zip(model.parameters(), tgt.parameters()):
                    q.lerp_(p, 0.01)
        if it >= model_steps // 2:                       # actor/critic once the model is half-trained
            if method == "tdmpc":
                la = model.actor_loss(b)
                opt_a.zero_grad(set_to_none=True); la.backward(); opt_a.step()
            else:
                if method == "dreamer":
                    model.model_loss(b)                  # refresh posterior start states
                la, ret = model.imagine_loss(b, slow_v=slow_v)
                opt_a.zero_grad(set_to_none=True); la.backward(); opt_a.step()
                f0 = model._starts if method == "dreamer" else None
                if method == "dreamer":
                    vin = torch.cat(model._starts, -1)
                else:
                    vin = model.s(b["obs"].reshape(-1, b["obs"].shape[-1])).detach()
                lv = F.mse_loss(model.v(vin).squeeze(-1), ret[:, 0])
                opt_v.zero_grad(set_to_none=True); lv.backward(); opt_v.step()
                with torch.no_grad():
                    for p, q in zip(model.v.parameters(), slow_v.parameters()):
                        q.lerp_(p, 0.02)
        if it % 1000 == 0:
            log(f"    step {it:6d} | model loss {lm.item():.3f}")


class Policy:
    """Stateful wrapper so common.evaluate can reset per episode."""
    def __init__(self, model):
        self.m = model.eval(); self.st = None

    def reset(self):
        self.st = None

    def __call__(self, o):
        a, self.st = self.m.act(o, self.st)
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["tdmpc", "jepa", "jepa_sigma", "dreamer"])
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--eps", type=int, default=12)
    ap.add_argument("--model-steps", type=int, default=6000)
    ap.add_argument("--actor-steps", type=int, default=4000)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--eval-n", type=int, default=20)
    a = ap.parse_args()
    tag = "grid" if a.grid else "beam"
    CK.mkdir(parents=True, exist_ok=True); FW.mkdir(parents=True, exist_ok=True)
    t0, rng = time.time(), np.random.default_rng(0)
    log = lambda s: print(f"[{a.method}/{tag} {time.time() - t0:5.0f}s] {s}", flush=True)
    D = K.make_env(K.SID[0], a.grid).observation_space.shape[0]
    model = build(a.method, D).to(DEV)
    buf, hist = Buffer(), []
    for rnd in range(a.rounds):
        state = None if rnd == 0 else {k: v.cpu() for k, v in model.state_dict().items()}
        d = collect(a.grid, a.eps, rnd, state, a.method, a.procs)
        buf.add(d)
        log(f"round {rnd}: +{len(d['obs'])} steps (buffer {len(buf.d['obs'])}), fails in new data {int(d['fail'].sum())}")
        train_round(model, buf, a.method, a.model_steps, a.actor_steps, rng, log)
        model.cpu(); quick = K.evaluate(Policy(model), a.grid, 4); model.to(DEV)
        hist.append(dict(round=rnd, score=K.score(quick), **{k: v["headline"] for k, v in quick.items()}))
        log(f"round {rnd} quick eval score {hist[-1]['score']}: " + " | ".join(f"{k}: {v['headline']}" for k, v in quick.items()))
    model.cpu()
    torch.save(model.state_dict(), CK / f"{a.method}_{tag}.pt")
    fp = K.evaluate(Policy(model), a.grid, a.eval_n)
    rep = dict(method=a.method, sensor=tag, rounds=hist, fp32={k: v["headline"] for k, v in fp.items()}, score_fp32=K.score(fp))
    if a.method in ("tdmpc", "jepa", "jepa_sigma"):       # chain models: int8 export, C parity, int8 evaluation
        chain = model.chain()
        q = X.quantize(chain, buf.d["obs"][rng.choice(len(buf.d["obs"]), min(4000, len(buf.d["obs"])), replace=False)])
        h = X.write_header(q, FW / f"policy_{a.method}_{tag}.h", "policy", note=f"{a.method} actor (world-model trained), {tag} sensor")
        ref = Policy(model)
        o = buf.d["obs"][:200]
        rep["chain_vs_torch"] = float(np.abs(np.stack([X.fp32_forward(chain, x) for x in o]) - np.stack([model.act(x, None)[0] for x in o])).max())
        rep["c_parity"] = X.c_parity(q, h, o)
        i8 = K.evaluate(X.Int8Actor(q), a.grid, a.eval_n)
        rep.update(int8={k: v["headline"] for k, v in i8.items()}, score_int8=K.score(i8), cost=X.cost(chain))
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    (CK / f"{a.method}_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
