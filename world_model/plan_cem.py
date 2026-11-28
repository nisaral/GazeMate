"""Model-predictive control in imagination with the learned world model (CEM).

At each control tick:
  1. update the latent state with the real camera image (posterior)
  2. sample N action sequences, roll them out with the *prior* (pure imagination)
  3. score by predicted reward, refit to the top-K, repeat
  4. execute the first action of the best plan

The planner only ever sees camera pixels — no privileged target position.
Usage: python world_model/plan_cem.py --episodes 20
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "world_model"))
sys.path.insert(0, str(ROOT / "sim"))
from rssm import RSSM  # noqa: E402
from collect import make_env  # noqa: E402


class CEMPlanner:
    def __init__(self, model, device, horizon=15, samples=1000, top_k=100, iters=5, gamma=0.97):
        self.m, self.dev = model, device
        self.H, self.N, self.K, self.iters, self.gamma = horizon, samples, top_k, iters, gamma
        self.reset()

    def reset(self):
        self.h, self.z = self.m.init_state(1, self.dev)
        self.a_prev = torch.zeros(1, 2, device=self.dev)
        self.mean = torch.zeros(self.H, 2, device=self.dev)

    @torch.no_grad()
    def act(self, image_uint8):
        x = self.m.preprocess(torch.as_tensor(image_uint8, device=self.dev)[None])
        e = self.m.enc(x)
        self.h, self.z, _, _ = self.m.obs_step(self.h, self.z, self.a_prev, e)

        mean, std = self.mean.clone(), torch.full_like(self.mean, 0.6)
        disc = self.gamma ** torch.arange(self.H, device=self.dev).float()
        for _ in range(self.iters):
            acts = (mean + std * torch.randn(self.N, self.H, 2, device=self.dev)).clamp(-1, 1)
            h, z = self.h.expand(self.N, -1), self.z.expand(self.N, -1)
            ret = torch.zeros(self.N, device=self.dev)
            for t in range(self.H):
                h, z, _ = self.m.img_step(h, z, acts[:, t])
                ret += disc[t] * self.m.rew(torch.cat([h, z], -1)).squeeze(-1)
            elite = acts[ret.topk(self.K).indices]
            mean, std = elite.mean(0), elite.std(0) + 0.05
        a = mean[0]
        self.mean = torch.cat([mean[1:], torch.zeros(1, 2, device=self.dev)])  # warm start
        self.a_prev = a[None]
        return a.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "checkpoints/world_model.pt"))
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(0)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = RSSM().to(dev)
    model.load_state_dict(torch.load(args.model, map_location=dev))
    model.eval()
    planner = CEMPlanner(model, dev, horizon=args.horizon, samples=args.samples,
                         top_k=args.samples // 10, iters=args.iters)

    env = make_env()
    rets, vis = [], []
    for ep in range(args.episodes):
        env.reset(seed=1000 + ep)   # same eval seeds as train_ppo.evaluate
        planner.reset()
        img, done, ret, seen = env.render(), False, 0.0, []
        while not done:
            _, r, term, trunc, info = env.step(planner.act(img))
            img = env.render()
            ret += r
            seen.append(info["visible"])
            done = term or trunc
        rets.append(ret)
        vis.append(np.mean(seen))
        print(f"ep {ep}: return {ret:6.1f}  visible {np.mean(seen):.0%}", flush=True)
    print(f"World-model CEM (H={args.horizon}, N={args.samples}): return {np.mean(rets):.2f}  target visible {np.mean(vis):.0%}")


if __name__ == "__main__":
    main()
