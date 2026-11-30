"""World model as teacher -> tiny int8 student (imagination planning, distilled), for the ESP32.

The world-model actors (wm_actor.py) ship only the *reflex* half of a world model: the chip has no time to plan.
Here the planning happens off the chip, at training time, and its decisions are distilled into the same 64x64
student as the DAgger winner:

Stage 1  Train a TD-MPC2-style latent world model (encoder, latent dynamics, reward, failure, twin Q, policy prior)
         on the robot's own sensors (obs_mode="mcu"), Dyna rounds exactly as in wm_actor.py.
Stage 2  The teacher is MPPI planning *inside that model*: every step it imagines N action sequences H steps ahead,
         scores them with predicted reward - 10 x predicted failure + terminal Q, and refits the sampling
         distribution to the best ones (TD-MPC2's planner). Unlike the privileged Oracle, this teacher sees only
         what the robot sees, so its skill comes entirely from imagination.
Stage 3  DAgger: the student drives, the planner labels every visited state, the student is retrained. The new
         transitions also refine the world model, so it stays accurate where the student actually goes.
Only the student ships (int8, same size as policy_distill_grid.h).

    python sim/biped/mcu/wm_teacher.py --grid
Writes checkpoints/mcu/wmteacher_<sensor>.{npz,json,pt}, firmware/policies/policy_wmteacher_<sensor>.h.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402
import export as X  # noqa: E402
import wm_actor as W  # noqa: E402
from distill import save_actor, train as train_mlp  # noqa: E402

ROOT = HERE.parents[2]
CK, FW = ROOT / "checkpoints" / "mcu", ROOT / "firmware" / "policies"
DEV = W.DEV
A = W.A


class Planner:
    """Batched MPPI in the TD-MPC latent space. plan(obs [E, D]) -> actions [E, A]; keeps a warm start per env."""
    def __init__(self, model, H=8, N=256, n_pi=32, iters=4, elites=32, temp=0.5, gamma=0.97, fail_w=10.0):
        self.m, self.H, self.N, self.n_pi, self.iters, self.k, self.temp = model, H, N, n_pi, iters, elites, temp
        self.disc = torch.tensor([gamma ** h for h in range(H)], device=DEV)
        self.gH, self.fail_w = gamma ** H, fail_w
        self.mean = None

    def reset(self, E):
        self.mean = torch.zeros(E, self.H, A, device=DEV)

    def keep(self, idx):
        self.mean = self.mean[idx]

    @torch.no_grad()
    def _value(self, z, acts):                        # z [B, Z], acts [B, H, A] -> [B]
        m, G = self.m, 0
        for h in range(self.H):
            za = torch.cat([z, acts[:, h]], -1)
            G = G + self.disc[h] * (m.rew(za).squeeze(-1) - self.fail_w * torch.sigmoid(m.fail(za).squeeze(-1)))
            z = W.simnorm(m.dyn(za))
        aT, _ = m.pi(z, sample=False)
        zaT = torch.cat([z, aT], -1)
        return G + self.gH * torch.minimum(m.q1(zaT), m.q2(zaT)).squeeze(-1)

    @torch.no_grad()
    def plan(self, obs):
        m, E, N, H = self.m, len(obs), self.N, self.H
        z0 = m.z(torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=DEV))      # [E, Z]
        zN = z0.repeat_interleave(N, 0)                                                   # [E*N, Z]
        # policy-prior trajectories (sampled), so the planner starts no worse than the actor
        zp, pi_acts = z0.repeat_interleave(self.n_pi, 0), []
        for _ in range(H):
            a, _ = m.pi(zp)
            pi_acts.append(a)
            zp = W.simnorm(m.dyn(torch.cat([zp, a], -1)))
        pi_acts = torch.stack(pi_acts, 1).reshape(E, self.n_pi, H, A)
        mean = torch.cat([self.mean[:, 1:], torch.zeros(E, 1, A, device=DEV)], 1)        # shift last plan by one step
        std = torch.full_like(mean, 0.5)
        n_g = N - self.n_pi
        for _ in range(self.iters):
            g = (mean[:, None] + std[:, None] * torch.randn(E, n_g, H, A, device=DEV)).clamp(-1, 1)
            acts = torch.cat([pi_acts, g], 1)                                             # [E, N, H, A]
            v = self._value(zN, acts.reshape(E * N, H, A)).reshape(E, N)
            top_v, top_i = v.topk(self.k, 1)
            elite = torch.gather(acts, 1, top_i[:, :, None, None].expand(-1, -1, H, A))   # [E, k, H, A]
            w = torch.softmax((top_v - top_v.max(1, keepdim=True)[0]) / self.temp, 1)[:, :, None, None]
            mean = (w * elite).sum(1)
            std = ((w * (elite - mean[:, None]) ** 2).sum(1)).sqrt().clamp(0.05, 1.0)
        self.mean = mean
        return mean[:, 0].clamp(-1, 1).cpu().numpy()


class PlannerPolicy:
    """Single-env wrapper so common.evaluate can score the teacher itself."""
    def __init__(self, planner):
        self.p = planner

    def reset(self):
        self.p.reset(1)

    def __call__(self, o):
        return self.p.plan(o[None])[0]


def gather(planner, student, grid, eps, it, batch=48):
    """Lockstep rollouts. Behaviour = planner (it 0) or student (it > 0); label = planner's action at every state.
    Returns labelled (obs, act) and a wm_actor-style transition dict for refining the world model."""
    specs = [(sid, 70000 + 1000 * it + 100 * k + j) for k, sid in enumerate(K.SID) for j in range(eps)]
    O, Y, tr, outcomes = [], [], [], {}
    for b0 in range(0, len(specs), batch):
        part = specs[b0:b0 + batch]
        envs = [K.make_env(sid, grid) for sid, _ in part]
        obs = [e.reset(seed=int(sd))[0] for e, (_, sd) in zip(envs, part)]
        rows = [[] for _ in part]
        live = list(range(len(part)))
        planner.reset(len(part))
        while live:
            ob = np.stack([obs[i] for i in live])
            lab = planner.plan(ob)
            act = lab if student is None else np.stack([X.fp32_forward(student, o) for o in ob])
            keep = []
            for j, i in enumerate(live):
                O.append(ob[j]); Y.append(lab[j])
                o2, r, term, trunc, info = envs[i].step(act[j])
                rows[i].append((ob[j], np.asarray(act[j], np.float32), r, term, info["fell_off"] or info["tipped"]))
                obs[i] = o2
                if term or trunc:
                    outcomes.setdefault(part[i][0], []).append(info["outcome"])
                else:
                    keep.append(j)
            live = [live[j] for j in keep]
            planner.keep(torch.as_tensor(keep, dtype=torch.long, device=DEV))
        for i, rw in enumerate(rows):
            tr += [(o, a, r, t, f, b0 + i) for o, a, r, t, f in rw]
    d = dict(obs=np.asarray([t[0] for t in tr], np.float32), act=np.asarray([t[1] for t in tr], np.float32),
             rew=np.asarray([t[2] for t in tr], np.float32), term=np.asarray([t[3] for t in tr], np.float32),
             fail=np.asarray([t[4] for t in tr], np.float32), ep=np.asarray([t[5] for t in tr]) + 5_000_000 + 100_000 * it)
    summ = "; ".join(f"{s}: {sorted(set(v))}" for s, v in outcomes.items())
    return np.asarray(O, np.float32), np.asarray(Y, np.float32), d, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--wm-rounds", type=int, default=5)
    ap.add_argument("--eps", type=int, default=16, help="world-model data: episodes per scenario per round")
    ap.add_argument("--model-steps", type=int, default=8000)
    ap.add_argument("--actor-steps", type=int, default=6000)
    ap.add_argument("--dagger-iters", type=int, default=5)
    ap.add_argument("--dagger-eps", type=int, default=12)
    ap.add_argument("--refine-steps", type=int, default=2000, help="world-model refinement after each DAgger round")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--teacher-eval-n", type=int, default=10)
    a = ap.parse_args()
    tag = "grid" if a.grid else "beam"
    CK.mkdir(parents=True, exist_ok=True); FW.mkdir(parents=True, exist_ok=True)
    t0, rng = time.time(), np.random.default_rng(0)
    log = lambda s: print(f"[wmteacher/{tag} {time.time() - t0:5.0f}s] {s}", flush=True)
    D = K.make_env(K.SID[0], a.grid).observation_space.shape[0]

    # stage 1: world model (same recipe as the TD-MPC2 actor job)
    model, buf = W.build("tdmpc", D).to(DEV), W.Buffer()
    for rnd in range(a.wm_rounds):
        state = None if rnd == 0 else {k: v.cpu() for k, v in model.state_dict().items()}
        d = W.collect(a.grid, a.eps, rnd, state, "tdmpc", a.procs)
        buf.add(d)
        log(f"world model round {rnd}: +{len(d['obs'])} steps (buffer {len(buf.d['obs'])})")
        W.train_round(model, buf, "tdmpc", a.model_steps, a.actor_steps, rng, log)
    model.eval()
    planner = Planner(model, H=a.horizon, N=a.samples)

    # stage 2 + 3: planner teaches, student drives (DAgger), world model refined on the student's data
    O, Y, d, summ = gather(planner, None, a.grid, a.dagger_eps, 0)
    log(f"dagger 0 (planner drives): {len(O)} labelled states; {summ}")
    npz = CK / f"wmteacher_{tag}.npz"
    for it in range(1, a.dagger_iters + 1):
        actor, loss = train_mlp(O, Y)
        save_actor(actor, npz)
        log(f"dagger {it}: student trained on {len(O)} states, loss {loss:.4f}")
        buf.add(d)
        model.train(); W.train_round(model, buf, "tdmpc", a.refine_steps, a.refine_steps, rng, log); model.eval()
        if it < a.dagger_iters:
            O2, Y2, d, summ = gather(planner, actor, a.grid, a.dagger_eps, it)
            log(f"dagger {it} (student drives): +{len(O2)} states; {summ}")
            O, Y = np.concatenate([O, O2]), np.concatenate([Y, Y2])
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, CK / f"wmteacher_model_{tag}.pt")

    # export + evaluation (student fp32 / int8, and the planner teacher itself)
    q = X.quantize(actor, O[rng.choice(len(O), min(4000, len(O)), replace=False)])
    h = X.write_header(q, FW / f"policy_wmteacher_{tag}.h", "policy", note=f"world-model planner (MPPI) teacher -> DAgger student, {tag} sensor")
    fp = K.evaluate(lambda o: X.fp32_forward(actor, o), a.grid, a.eval_n)
    i8 = K.evaluate(X.Int8Actor(q), a.grid, a.eval_n)
    rep = dict(method="wmteacher", sensor=tag, cost=X.cost(actor), c_parity=X.c_parity(q, h, O[:300]),
               fp32={k: v["headline"] for k, v in fp.items()}, int8={k: v["headline"] for k, v in i8.items()},
               score_fp32=K.score(fp), score_int8=K.score(i8))
    log(f"student scores: fp32 {rep['score_fp32']}, int8 {rep['score_int8']}; scoring the planner teacher")
    if a.teacher_eval_n > 0:
        te = K.evaluate(PlannerPolicy(planner), a.grid, a.teacher_eval_n)
        rep.update(teacher={k: v["headline"] for k, v in te.items()}, teacher_score=K.score(te), teacher_eval_n=a.teacher_eval_n)
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    (CK / f"wmteacher_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
