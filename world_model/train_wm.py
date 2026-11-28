"""Train the RSSM world model on collected sim episodes.

  * train/val split by whole episodes (no leakage between neighbouring frames)
  * dataset lives on the GPU as uint8 (host-side fancy indexing was the bottleneck)
  * half of each batch is drawn from windows that contain a visible target
  * at the end: open-loop imagination check - from 5 observed frames, imagine 15 steps with
    the prior using the logged actions, and score the aux head's visibility prediction

Usage: python world_model/train_wm.py --data data/sim_episodes.npz --steps 25000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "world_model"))
from rssm import RSSM  # noqa: E402


class Data:
    def __init__(self, arrays, T, device):
        self.arrays, self.T, self.dev = arrays, T, device
        self.t = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
        for k in ("actions", "rewards", "labels"):
            self.t[k] = self.t[k].float()
        n = len(arrays["actions"])
        starts = np.arange(n - T)
        vis = arrays["labels"][:, 0] > 0.5
        cs = np.concatenate([[0], np.cumsum(vis)])
        has_vis = (cs[starts + T] - cs[starts]) > 0
        self.all = torch.as_tensor(starts, device=device)
        self.vis = torch.as_tensor(starts[has_vis], device=device)
        self.summary = (f"{n} frames, {vis.mean():.0%} with target visible, "
                        f"{has_vis.mean():.0%} of windows contain it")

    def batch(self, B, gen, vis_frac=0.5):
        h = int(B * vis_frac)
        i1 = self.all[torch.randint(len(self.all), (B - h,), device=self.dev, generator=gen)]
        i2 = self.vis[torch.randint(len(self.vis), (h,), device=self.dev, generator=gen)]
        idx = torch.cat([i1, i2])[:, None] + torch.arange(self.T, device=self.dev)[None]
        firsts = self.t["firsts"][idx].clone()
        firsts[:, 0] = True
        return (self.t["images"][idx], self.t["actions"][idx], self.t["rewards"][idx],
                firsts, self.t["labels"][idx])


def split_by_episode(data, frac=0.9):
    ep_starts = np.flatnonzero(data["firsts"])
    cut = ep_starts[int(len(ep_starts) * frac)]
    return ({k: v[:cut] for k, v in data.items()}, {k: v[cut:] for k, v in data.items()})


@torch.no_grad()
def open_loop_eval(model, val_arrays, ctx=5, horizon=15, n=512, device="cpu"):
    """Visibility accuracy of the aux head: filtered (posterior) vs imagined k steps ahead.
    Uses uniformly sampled windows (no oversampling) so the baseline is honest."""
    T = ctx + horizon
    dl = Data(val_arrays, T, device)
    gen = torch.Generator(device=device).manual_seed(123)
    imgs, acts, _, firsts, labels = dl.batch(n, gen, vis_frac=0.0)
    ok = ~firsts[:, 1:].any(1)                     # windows inside a single episode
    imgs, acts, labels = imgs[ok], acts[ok], labels[ok]
    x = model.preprocess(imgs)
    e = model.enc(x.flatten(0, 1)).view(x.shape[0], T, -1)
    h, z = model.init_state(x.shape[0], device)
    a_prev = torch.zeros_like(acts[:, 0])
    for t in range(ctx):
        h, z, _, _ = model.obs_step(h, z, a_prev, e[:, t])
        a_prev = acts[:, t]
    pred = model.aux(torch.cat([h, z], -1))[:, 0] > 0
    filt = (pred.float() == labels[:, ctx - 1, 0]).float().mean().item()
    accs = []
    for k in range(horizon):
        h, z, _ = model.img_step(h, z, acts[:, ctx - 1 + k])
        pred = model.aux(torch.cat([h, z], -1))[:, 0] > 0
        accs.append((pred.float() == labels[:, ctx + k, 0]).float().mean().item())
    p = labels[:, ctx:, 0].mean().item()
    print(f"open-loop check ({ok.sum().item()} windows): filtered vis-acc {filt:.1%} | imagined "
          f"+1 {accs[0]:.1%}  +5 {accs[4]:.1%}  +10 {accs[9]:.1%}  +15 {accs[14]:.1%} "
          f"| majority-class baseline {max(p, 1 - p):.1%}")
    return filt, accs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/sim_episodes.npz"))
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default=str(ROOT / "checkpoints/world_model.pt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = np.load(args.data)
    data = {k: raw[k] for k in raw.files}
    tr, va = split_by_episode(data)
    train, val = Data(tr, args.seq, device), Data(va, args.seq, device)
    print(f"device={device}\ntrain: {train.summary}\nval:   {val.summary}")

    torch.manual_seed(0)
    model = RSSM().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.45 * (1 + np.cos(np.pi * s / args.steps))))
    gen = torch.Generator(device=device).manual_seed(0)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        loss, info, _ = model.loss(*train.batch(args.batch, gen))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                _, v, _ = model.loss(*val.batch(64, gen))
            model.train()
            print(f"step {step:6d} | train recon {info['recon']:.1f} rew {info['reward']:.4f} "
                  f"kl {info['kl']:.2f} vis {info['vis_acc']:.1%} | val recon {v['recon']:.1f} "
                  f"rew {v['reward']:.4f} vis {v['vis_acc']:.1%} uv {v['uv_err']:.3f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)
    model.eval()
    open_loop_eval(model, va, device=device)


if __name__ == "__main__":
    main()
