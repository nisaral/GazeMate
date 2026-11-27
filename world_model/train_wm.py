"""Train the RSSM world model on collected sim episodes.
Usage: python world_model/train_wm.py --data data/sim_episodes.npz --steps 20000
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


def sample_batch(data, B, T, rng, device):
    N = len(data["actions"])
    idx = rng.integers(0, N - T, size=B)[:, None] + np.arange(T)[None]
    firsts = data["firsts"][idx].copy()
    firsts[:, 0] = True
    to = lambda a, dt=None: torch.as_tensor(a, device=device, dtype=dt)  # noqa: E731
    return (to(data["images"][idx]), to(data["actions"][idx], torch.float32),
            to(data["rewards"][idx], torch.float32), to(firsts, torch.bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/sim_episodes.npz"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--out", default=str(ROOT / "checkpoints/world_model.pt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = np.load(args.data)
    data = {k: raw[k] for k in raw.files}
    n = len(data["actions"])
    split = int(n * 0.9)
    train = {k: v[:split] for k, v in data.items()}
    val = {k: v[split:] for k, v in data.items()}
    print(f"{n} frames  device={device}")

    model = RSSM().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        batch = sample_batch(train, args.batch, args.seq, rng, device)
        loss, info, _ = model.loss(*batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()
        if step % 500 == 0:
            with torch.no_grad():
                _, vinfo, _ = model.loss(*sample_batch(val, args.batch, args.seq, rng, device))
            print(f"step {step:6d}  train recon {info['recon']:.1f} rew {info['reward']:.4f} "
                  f"kl {info['kl']:.2f} | val recon {vinfo['recon']:.1f} rew {vinfo['reward']:.4f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
