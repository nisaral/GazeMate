"""Teacher -> student distillation with DAgger, producing an int8 actor for the ESP32.

The teacher (controllers.Oracle) sees simulator ground truth (true edge distance, step height, heading). The student
is a small MLP on the robot's own sensors (obs_mode="mcu") with residual outputs. DAgger: the student drives, the
teacher labels every visited state, the dataset grows, the student is retrained. This fixes the classic imitation
failure where a student drifts into states the teacher never showed it.

    python sim/biped/mcu/distill.py --grid          # VL53L5CX 8x8 grid
    python sim/biped/mcu/distill.py                 # single VL53L0X beam
Writes checkpoints/mcu/distill_<sensor>.npz (fp32 actor), firmware/policies/policy_distill_<sensor>.h (int8).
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

ROOT = HERE.parents[2]
CK = ROOT / "checkpoints" / "mcu"
FW = ROOT / "firmware" / "policies"


def _rollouts(args):
    sid, grid, seeds, actor_npz, beta = args[:5]
    cam_edge = args[5] if len(args) > 5 else False
    import common as K2
    env = K2.make_env(sid, grid, cam_edge=cam_edge)
    rng = np.random.default_rng(seeds[0])
    teacher = K2.OracleResidual(env.task, seed=seeds[0])
    if actor_npz is None:
        policy = lambda o: teacher_last[0]
    else:
        d = np.load(actor_npz, allow_pickle=True)
        actor = dict(layers=list(d["layers"]), mean=d["mean"], std=d["std"])
        # DAgger with mixing: with probability beta the teacher's action is executed, else the student's
        policy = lambda o: teacher_last[0] if rng.random() < beta else X.fp32_forward(actor, o)
    obs_all, act_all, res = [], [], []
    for sd in seeds:
        teacher_last = [np.zeros(4, np.float32)]

        def tlabel(o, info):
            a = teacher(o, info)
            teacher_last[0] = a
            return a
        r, pairs = K2.run(env, policy, sd, oracle=type("T", (), {"reset": lambda s, i: teacher.reset(i), "__call__": lambda s, o, i: tlabel(o, i)})())
        obs_all += [p[0] for p in pairs]
        act_all += [p[1] for p in pairs]
        res.append(r["outcome"])
    return np.asarray(obs_all, np.float32), np.asarray(act_all, np.float32), sid, res


def gather(grid, eps, it, actor_npz, procs, sids=None, beta=0.0, cam_edge=False):
    jobs = [(sid, grid, [K.SEED_OFF + 10000 + 1000 * it + 100 * k + j for j in range(eps)], actor_npz, beta, cam_edge) for k, sid in enumerate(sids or K.SID)]
    with mp.Pool(min(procs, len(jobs))) as pool:
        outs = pool.map(_rollouts, jobs)
    O = np.concatenate([o for o, _, _, _ in outs])
    A = np.concatenate([a for _, a, _, _ in outs])
    print(f"  iter {it}: {len(O)} labelled states; outcomes " + "; ".join(f"{s}: {sorted(set(r))}" for _, _, s, r in outs), flush=True)
    return O, A


def train(O, A, hidden=64, epochs=60, dev="cuda" if torch.cuda.is_available() else "cpu"):
    mean, std = O.mean(0), O.std(0) + 1e-3
    net = nn.Sequential(nn.Linear(O.shape[1], hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, A.shape[1]), nn.Tanh()).to(dev)
    x = torch.as_tensor((O - mean) / std, device=dev)
    y = torch.as_tensor(A, device=dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    n = len(x)
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            loss = ((net(x[idx]) - y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    # fold normalisation into the exported actor
    return X.actor_from_torch(net.cpu(), mean, std), float(loss)


def save_actor(actor, path):
    np.savez(path, layers=np.array(actor["layers"], dtype=object), mean=actor["mean"], std=actor["std"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--eps", type=int, default=10, help="episodes per scenario per iteration")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--eval-n", type=int, default=10)
    ap.add_argument("--sids", default="", help="train only on these scenarios, e.g. dock,pushbox,follow,dodge")
    ap.add_argument("--robot", default="biped", choices=["biped", "biped_plus"])
    ap.add_argument("--name", default="distill")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--beta0", type=float, default=0.0, help="teacher-mixing probability on the first DAgger round, decays linearly to 0")
    ap.add_argument("--cam-edge", action="store_true", help="include 4-col camera visual edge strip (flags & 8)")
    ap.add_argument("--lens", default="normal", choices=["normal", "wide"], help="camera lens: the kit lens or the 160 deg one")
    ap.add_argument("--ball", action="store_true", help="add the ball's position and velocity as 4 inputs (flags & 32)")
    ap.add_argument("--refit", action="store_true", help="also export with the int8 last layer refitted (export.refit_output); ship whichever int8 brain scores higher")
    a = ap.parse_args()
    K.seed_all()
    import os
    os.environ["GAZEMATE_LENS"] = a.lens
    os.environ["GAZEMATE_BALL"] = str(int(a.ball))
    os.environ["GAZEMATE_ROBOT"] = a.robot
    K.ROBOT = a.robot
    sids = [x for x in a.sids.split(",") if x] or None
    tag = "grid" if a.grid else "beam"
    CK.mkdir(parents=True, exist_ok=True); FW.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    O, A = gather(a.grid, a.eps, 0, None, a.procs, sids, cam_edge=a.cam_edge)                 # teacher drives
    npz = CK / f"{a.name}_{tag}.npz"
    for it in range(1, a.iters + 1):
        actor, loss = train(O, A, a.hidden, a.epochs)
        save_actor(actor, npz)
        print(f"iter {it}: trained on {len(O)} states, loss {loss:.4f}, {time.time() - t0:.0f} s", flush=True)
        if it < a.iters:
            beta = a.beta0 * (1 - (it - 1) / max(1, a.iters - 1))
            O2, A2 = gather(a.grid, a.eps, it, str(npz), a.procs, sids, beta, cam_edge=a.cam_edge)   # student drives, teacher labels
            O, A = np.concatenate([O, O2]), np.concatenate([A, A2])
    q = X.quantize(actor, O[np.random.default_rng(0).choice(len(O), min(4000, len(O)), replace=False)])
    extra = {}
    if a.refit:                                           # small brains lose more to rounding: try the refitted last layer too
        calib = O[np.random.default_rng(1).choice(len(O), min(40000, len(O)), replace=False)]
        qr = X.refit_output(X.quantize(actor, calib), actor, calib)
        s_plain = K.score(K.evaluate(X.Int8Actor(q), a.grid, a.eval_n, sids=sids, cam_edge=a.cam_edge))
        s_refit = K.score(K.evaluate(X.Int8Actor(qr), a.grid, a.eval_n, sids=sids, cam_edge=a.cam_edge))
        extra = dict(score_int8_plain=s_plain, score_int8_refit=s_refit, int8_export="refit" if s_refit > s_plain else "plain")
        print(f"int8 plain {s_plain}, refit {s_refit}", flush=True)
        if s_refit > s_plain:
            q = qr
    h = X.write_header(q, FW / f"policy_{a.name}_{tag}.h", "policy", note=f"DAgger student, {tag} sensor, obs_mode=mcu, residual actions")
    X.write_brain(q, FW / f"brain_{a.name}_{tag}.gmb", name=f"{a.name}_{tag}", grid=a.grid, cam_edge=a.cam_edge, wide=a.lens == "wide", ball=a.ball,
                  arena=any(x in ("dock", "pushbox", "follow", "dodge", "dock8", "pushbox8", "follow8", "dodge8", "patrol_dock", "seek_box", "seek_ball", "line", "dock_dim", "seek_dim") for x in (sids or [])),
                  arena8=any(K.SCN[x].get("task") in ("patrol_dock", "seek_box", "seek_ball", "line") or (K.SCN[x].get("world_params") or {}).get("arena8")
                             for x in (sids or [])))   # upload over Wi-Fi
    parity = X.c_parity(q, h, O[:300])
    fp = K.evaluate(lambda o: X.fp32_forward(actor, o), a.grid, a.eval_n, sids=sids, cam_edge=a.cam_edge)
    i8 = K.evaluate(X.Int8Actor(q), a.grid, a.eval_n, sids=sids, cam_edge=a.cam_edge)
    rep = dict(method=a.name, sensor=tag, cam_edge=a.cam_edge, lens=a.lens, ball=a.ball, sids=sids or K.SID, robot=a.robot, cost=X.cost(actor), c_parity=parity, fp32={k: v["headline"] for k, v in fp.items()},
               int8={k: v["headline"] for k, v in i8.items()}, score_fp32=K.score(fp), score_int8=K.score(i8), minutes=round((time.time() - t0) / 60, 1), **extra)
    (CK / f"{a.name}_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
