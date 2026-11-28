"""Dreamer-style behaviour learning: train an actor-critic purely inside the frozen world model.

  1. encode real sequences from the dataset -> posterior latent states (starting points)
  2. from each start, imagine H steps with the actor and the RSSM prior (no simulator)
  3. critic regresses lambda-returns of predicted reward; actor maximises them by
     backpropagating through the learned dynamics (DreamerV1/V3-style), plus entropy

The learned value lets the agent reason beyond the imagination horizon, which pure CEM over
a 15-step window can't (search needs it). At test time it sees only camera pixels.

Usage:
  python world_model/train_actor.py --steps 20000
  python world_model/train_actor.py --eval-only --episodes 20
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "world_model"))
sys.path.insert(0, str(ROOT / "sim"))
from rssm import RSSM, mlp  # noqa: E402
from train_wm import Data, split_by_episode  # noqa: E402

FEAT = 256 + 32


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(FEAT, 4)

    def forward(self, f):
        mean, std = self.net(f).chunk(2, -1)
        return torch.tanh(mean), F.softplus(std) * 0.5 + 0.05   # mean in [-1, 1]

    def sample(self, f):
        mean, std = self(f)
        dist = torch.distributions.Normal(mean, std)
        a = dist.rsample()
        return a.clamp(-1, 1), dist.entropy().sum(-1)


def lambda_returns(r, v, gamma, lam):
    """r: (H,B) rewards for steps 1..H, v: (H+1,B) values of states 0..H -> (H,B) returns."""
    out, last = [], v[-1]
    for t in reversed(range(r.shape[0])):
        last = r[t] + gamma * ((1 - lam) * v[t + 1] + lam * last)
        out.append(last)
    return torch.stack(out[::-1])


@torch.no_grad()
def start_states(wm, batch):
    imgs, acts, _, firsts, _ = batch
    B, T = acts.shape[:2]
    e = wm.enc(wm.preprocess(imgs).flatten(0, 1)).view(B, T, -1)
    h, z = wm.init_state(B, imgs.device)
    a_prev = torch.zeros_like(acts[:, 0])
    hs, zs = [], []
    for t in range(T):
        m = (~firsts[:, t]).float().unsqueeze(-1)
        h, z, a_prev = h * m, z * m, a_prev * m
        h, z, _, _ = wm.obs_step(h, z, a_prev, e[:, t])
        hs.append(h); zs.append(z)
        a_prev = acts[:, t]
    return torch.stack(hs, 1).flatten(0, 1), torch.stack(zs, 1).flatten(0, 1)


def evaluate(wm, actor, episodes, device, seed0=1000):
    from collect import make_env
    env = make_env()
    rets, vis = [], []
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        h, z = wm.init_state(1, device)
        a_prev = torch.zeros(1, 2, device=device)
        img, done, ret, seen = env.render(), False, 0.0, []
        while not done:
            with torch.no_grad():
                e = wm.enc(wm.preprocess(torch.as_tensor(img, device=device)[None]))
                h, z, _, _ = wm.obs_step(h, z, a_prev, e)
                a_prev = actor(torch.cat([h, z], -1))[0]
            _, r, term, trunc, info = env.step(a_prev[0].cpu().numpy())
            img = env.render()
            ret += r
            seen.append(info["visible"])
            done = term or trunc
        rets.append(ret); vis.append(np.mean(seen))
        print(f"ep {ep}: return {ret:6.1f}  visible {np.mean(seen):.0%}", flush=True)
    print(f"World-model actor-critic: return {np.mean(rets):.2f}  target visible {np.mean(vis):.0%}")
    return np.mean(rets), np.mean(vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/sim_episodes.npz"))
    ap.add_argument("--wm", default=str(ROOT / "checkpoints/world_model.pt"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints/wm_actor.pt"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--gamma", type=float, default=0.97)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=3e-3)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    wm = RSSM().to(dev)
    wm.load_state_dict(torch.load(args.wm, map_location=dev))
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    actor = Actor().to(dev)

    if args.eval_only:
        actor.load_state_dict(torch.load(args.out, map_location=dev))
        evaluate(wm, actor, args.episodes, dev)
        return

    critic = mlp(FEAT, 1).to(dev)
    target = copy.deepcopy(critic)
    a_opt = torch.optim.Adam(actor.parameters(), lr=8e-5, eps=1e-5)
    c_opt = torch.optim.Adam(critic.parameters(), lr=2e-4, eps=1e-5)

    raw = np.load(args.data)
    tr, _ = split_by_episode({k: raw[k] for k in raw.files})
    data = Data(tr, 16, dev)
    gen = torch.Generator(device=dev).manual_seed(1)
    disc = args.gamma ** torch.arange(args.horizon, device=dev).float()
    best, t0 = -1e9, time.time()
    for step in range(1, args.steps + 1):
        h, z = start_states(wm, data.batch(64, gen, vis_frac=0.3))     # 1024 starts
        feats, ents = [torch.cat([h, z], -1)], []
        for _ in range(args.horizon):
            a, ent = actor.sample(feats[-1].detach())
            h, z, _ = wm.img_step(h, z, a)
            feats.append(torch.cat([h, z], -1))
            ents.append(ent)
        f = torch.stack(feats)                                 # (H+1, N, F)
        r = wm.rew(f[1:]).squeeze(-1)                          # reward of step t -> state t+1
        v = target(f).squeeze(-1)
        ret = lambda_returns(r, v, args.gamma, args.lam)       # (H, N)
        # Each imagined step is weighted by the discount, so value far ahead counts for less.
        actor_loss = -(disc[:, None] * ret).mean() - args.ent * torch.stack(ents).mean()
        a_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 100.0)
        a_opt.step()

        c_pred = critic(f[:-1].detach()).squeeze(-1)
        critic_loss = F.mse_loss(c_pred, ret.detach())
        c_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 100.0)
        c_opt.step()
        with torch.no_grad():                                  # slow target critic
            for pt, pc in zip(target.parameters(), critic.parameters()):
                pt.lerp_(pc, 0.02)

        if step % 500 == 0:
            print(f"step {step:6d} | imagined return {ret[0].mean():.3f}  reward/step {r.mean():.3f} "
                  f"critic {critic_loss.item():.4f}  entropy {torch.stack(ents).mean():.2f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            torch.save(actor.state_dict(), args.out.replace(".pt", f"_{step}.pt"))
            _, vis = evaluate(wm, actor, 5, dev, seed0=2000)  # held-out tuning seeds, not 1000+
            if vis > best:
                best = vis
                torch.save(actor.state_dict(), args.out)
                print(f"  new best on tuning seeds ({vis:.0%}) -> {args.out}")
    actor.load_state_dict(torch.load(args.out, map_location=dev))
    print("final evaluation on test seeds 1000+:")
    evaluate(wm, actor, args.episodes, dev)


if __name__ == "__main__":
    main()
