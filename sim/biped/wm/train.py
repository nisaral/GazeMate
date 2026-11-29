"""Train one world-model family on the collected dataset and report held-out quality.

    python sim/biped/wm/train.py --method dreamer --steps 20000
    python sim/biped/wm/train.py --method tdmpc
    python sim/biped/wm/train.py --method jepa
    python sim/biped/wm/train.py --method wam            # imitation of the oracle + future embeddings
    python sim/biped/wm/train.py --method wam_noworld    # ablation: same network, no world-prediction loss

Held-out evaluation (episodes split off by id, never trained on):
    planners (dreamer/tdmpc/jepa): imagine 12 steps open-loop with the logged actions, then compare the label head's
        predicted toe-to-edge distance with the truth (cm error at +0.5 s and +1.2 s), and how well the fail head
        separates steps that end in a fall/tip within 1 s (AUC).
    wam: action error vs the oracle on held-out oracle episodes.
Checkpoints: checkpoints/wm_<method>.pt ; metrics appended to checkpoints/wm_metrics.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nets  # noqa: E402

ROOT = HERE.parents[2]
DATA = ROOT / "data" / "wm"
CKPT = ROOT / "checkpoints"


class WMData:
    def __init__(self, device, gamma=0.97, fail_window=10):
        parts = [np.load(f) for f in sorted(DATA.glob("*.npz"))]
        assert parts, f"no data in {DATA}: run sim/biped/wm/collect.py first"
        cat = lambda k: np.concatenate([p[k] for p in parts])
        ep_off, eps, tasks = 0, [], []
        for p in parts:
            eps.append(p["episode"] + ep_off)
            ep_off += int(p["episode"].max()) + 1
            tasks.append(np.full(len(p["episode"]), int(p["task"])))
        self.episode = np.concatenate(eps)
        task = np.concatenate(tasks)
        reward, terminal, fail = cat("reward"), cat("terminal"), cat("fail")
        N = len(reward)
        ret, fail_soon = np.zeros(N, np.float32), np.zeros(N, np.float32)
        # per-episode discounted returns and "fails within the next second" labels
        starts = np.r_[0, np.where(np.diff(self.episode) != 0)[0] + 1]
        ends = np.r_[starts[1:], N]
        for s, e in zip(starts, ends):
            g = 0.0
            for i in range(e - 1, s - 1, -1):
                g = reward[i] + gamma * g * (0.0 if terminal[i] else 1.0)
                ret[i] = g
            fidx = np.where(fail[s:e])[0]
            for fi in fidx:
                fail_soon[max(s, s + fi - fail_window):s + fi + 1] = 1.0
        T = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)
        self.d = dict(frame=torch.as_tensor(cat("frame"), device=device), prop=T(cat("prop")), action=T(cat("action")),
                      reward=T(reward), terminal=T(terminal, torch.bool), fail=T(fail), fail_soon=T(fail_soon),
                      label=T(cat("label")), task=T(task, torch.long), ret=T(ret), behaviour=T(cat("behaviour"), torch.long))
        self.starts, self.ends = starts, ends
        self.N, self.device = N, device
        ep_ids = np.unique(self.episode)
        self.val_eps = set(ep_ids[::10].tolist())
        self.ep_of_start = self.episode[starts]
        print(f"data: {N} steps, {len(starts)} episodes ({len(self.val_eps)} held out), fails {int(fail.sum())}, "
              f"frames {self.d['frame'].element_size() * self.d['frame'].nelement() / 1e9:.2f} GB on {device}")

    def batch(self, B, L, split="train", behaviour=None, rng=np.random):
        """Random length-L windows inside single episodes."""
        ok = np.array([(e - s) >= L and ((ep in self.val_eps) == (split == "val")) for s, e, ep in zip(self.starts, self.ends, self.ep_of_start)])
        if behaviour is not None:
            beh = self.d["behaviour"][torch.as_tensor(self.starts, device=self.device)].cpu().numpy()
            ok &= beh == behaviour
        idx_ep = np.where(ok)[0]
        lens = (self.ends - self.starts)[idx_ep] - L + 1
        pick = rng.choice(idx_ep, B, p=lens / lens.sum())
        off = np.array([rng.integers(0, self.ends[i] - self.starts[i] - L + 1) for i in pick]) + self.starts[pick]
        ix = torch.as_tensor(off[:, None] + np.arange(L)[None], device=self.device)
        return {k: v[ix] for k, v in self.d.items()}


def make(method):
    if method == "dreamer":
        return nets.Dreamer(), 16
    if method == "tdmpc":
        m = nets.TDMPC(); m.make_target(); return m, 8
    if method == "jepa":
        m = nets.JEPA(); m.make_target(); return m, 9
    if method in ("wam", "wam_noworld"):
        m = nets.WAM(world_weight=0.0 if method == "wam_noworld" else 1.0); m.make_target(); return m, 9
    raise ValueError(method)


@torch.no_grad()
def evaluate(model, data, method, n=256):
    model.eval()
    out = {}
    if method.startswith("wam"):
        b = data.batch(n, 9, "val", behaviour=0)               # behaviour 0 = oracle
        _, info = model.loss(b)
        out = dict(val_action_mse=round(info["act"], 4), val_world_cos=round(1 - info["world"], 3))
    else:
        L, H, ctx = 16, 12, 4
        b = data.batch(n, ctx + H, "val")
        task = b["task"][:, 0]
        if method == "dreamer":
            e = model.enc(b["frame"], b["prop"])
            h, z = model.initial(n, data.device)
            a_prev = torch.zeros(n, 2, device=data.device)
            for t in range(ctx):
                h, z, _, _ = model.obs_step(h, z, a_prev, task, e[:, t]); a_prev = b["action"][:, t]
            labs, fails = [], []
            for k in range(H):
                h, p = model.img_step(h, z, b["action"][:, ctx - 1 + k] if k else a_prev, task)
                z = model._sample(p)
                f = torch.cat([h, z], -1)
                labs.append(model.heads.label(f)); fails.append(torch.sigmoid(model.heads.fail(f).squeeze(-1)))
        else:
            enc = model.encode if method == "tdmpc" else model.enc
            s = enc(b["frame"][:, ctx - 1], b["prop"][:, ctx - 1])
            labs, fails = [], []
            for k in range(H):
                a = b["action"][:, ctx - 1 + k]
                sa = torch.cat([s, a], -1)
                fails.append(torch.sigmoid(model.heads.fail(sa).squeeze(-1)))
                s = model.step(s, a, task)
                labs.append(model.heads.label(s))
        lab = torch.stack(labs, 1)                                # predicted labels for steps ctx..ctx+H-1
        true = b["label"][:, ctx:ctx + H]
        err = (lab[..., 0] - true[..., 0]).abs() * 100            # toe-to-edge, cm
        fs = torch.stack(fails, 1).flatten().cpu().numpy()
        o = ctx if method == "dreamer" else ctx - 1              # dreamer scores the state after the step
        ys = b["fail_soon"][:, o:o + H].flatten().cpu().numpy()
        auc = float("nan")
        if 0 < ys.sum() < len(ys):
            order = np.argsort(fs); r = np.empty(len(fs)); r[order] = np.arange(len(fs))
            auc = (r[ys == 1].mean() - (ys.sum() - 1) / 2) / (len(ys) - ys.sum())
        out = dict(edge_err_cm_0_5s=round(err[:, 4].mean().item(), 2), edge_err_cm_1_2s=round(err[:, H - 1].mean().item(), 2),
                   fail_auc=round(float(auc), 3))
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["dreamer", "tdmpc", "jepa", "wam", "wam_noworld"])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    data = WMData(dev)
    model, L = make(a.method)
    model.to(dev)
    if getattr(model, "target", None) is not None:
        model.target.to(dev)
    params = [p for n, p in model.named_parameters() if not n.startswith("target.")]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    beh = 0 if a.method.startswith("wam") else None
    t0, rng = time.time(), np.random.default_rng(0)
    for it in range(1, a.steps + 1):
        b = data.batch(a.batch, L, "train", behaviour=beh, rng=rng)
        loss, info = model.loss(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 100.0)
        opt.step(); sched.step()
        if hasattr(model, "ema") and model.target is not None:
            model.ema()
        if it % 1000 == 0 or it == a.steps:
            ev = evaluate(model, data, a.method)
            print(f"{a.method} {it:6d} | loss {loss.item():.3f} | " + " ".join(f"{k} {v:.3f}" for k, v in info.items())
                  + f" | val {ev} | {time.time() - t0:.0f} s", flush=True)
    CKPT.mkdir(exist_ok=True)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("target.")}
    torch.save(dict(method=a.method, state=sd), CKPT / f"wm_{a.method}.pt")
    mpath = CKPT / "wm_metrics.json"
    m = json.loads(mpath.read_text()) if mpath.exists() else {}
    m[a.method] = dict(steps=a.steps, minutes=round((time.time() - t0) / 60, 1), **evaluate(model, data, a.method, n=512))
    mpath.write_text(json.dumps(m, indent=1))
    print("saved", CKPT / f"wm_{a.method}.pt", m[a.method])


if __name__ == "__main__":
    main()
