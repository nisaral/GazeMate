"""Record what the world-action model *dreams* during real edge runs, for the Dream Lab's "Watch it dream" panel.

The WAM's student drives (it is what ships). At every step the WAM is also asked to generate its 1.5 s future: the
imagined distance-sensor readings, the imagined 4x4 depth zones and the imagined speed commands. The real values that
followed are recorded alongside, so the page can show dream vs reality at any moment.

    python sim/biped/mcu/export_dreams.py --name wam2
Writes docs/sim/data/dreams.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402
import export as X  # noqa: E402
import wam_teacher as T  # noqa: E402

ROOT = HERE.parents[2]
CK, OUT = ROOT / "checkpoints" / "mcu", ROOT / "docs" / "sim" / "data" / "dreams.json"
TOF = 5                       # obs index of the single-beam distance, min(tof, 0.5) / 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="wam2")
    ap.add_argument("--seeds", default="5000,5001,5003")
    ap.add_argument("--scenario", default="edge")
    ap.add_argument("--beam", action="store_true")
    ap.add_argument("--cam-edge", action="store_true")
    a = ap.parse_args()
    tag = "beam" if a.beam else "grid"
    ck = torch.load(CK / f"{a.name}_model_{tag}.pt", map_location=T.DEV)
    cam_edge = a.cam_edge or bool(ck.get("cam_edge", False))
    env = K.make_env(a.scenario, not a.beam, cam_edge=cam_edge)
    D = env.observation_space.shape[0]
    film = any(k.startswith("cond.") for k in ck["net"])
    res_obs = bool(ck.get("res_obs", False))
    hidden = int(ck.get("hidden", 512))
    wam = T.WAM(D, H=ck["H"], film=film, zero_noise=film, hidden=hidden, res_obs=res_obs)
    wam.net.load_state_dict(ck["net"])
    wam.mean, wam.std = ck["mean"].to(T.DEV), ck["std"].to(T.DEV)
    wam.obs_mu = ck.get("obs_mu", ck["mean"]).to(T.DEV)
    wam.obs_sd = ck.get("obs_sd", ck["std"]).to(T.DEV)
    wam.net.eval(); wam.reset(1)
    d = np.load(CK / f"{a.name}_{tag}.npz", allow_pickle=True)
    student = dict(layers=list(d["layers"]), mean=d["mean"], std=d["std"])
    H = ck["H"]
    g_sl = slice(-20, -4) if cam_edge else slice(-16, None)
    runs = []
    for sd in [int(s) for s in a.seeds.split(",")]:
        o, info = env.reset(seed=sd)
        steps, done = [], False
        while not done:
            acts, fut = wam.generate(o[None])
            fut, acts = fut[0].cpu().numpy(), acts[0].cpu().numpy()
            a_s = X.fp32_forward(student, o)
            rec = dict(tof=round(float(o[TOF]) * 50, 1), edge=round(float(info["toe_to_edge"]) * 100, 1),
                       grid=[] if a.beam else np.round(o[g_sl], 2).tolist(), speed=round(float(a_s[0]), 2),
                       d_grid=[] if a.beam else [np.round(fut[k, g_sl], 2).tolist() for k in (4, 9, H - 1)],
                       d_tof=[round(float(fut[k, TOF]) * 50, 1) for k in (4, 9, H - 1)],
                       d_speed=np.round(acts[:, 0], 2).tolist())
            if cam_edge:
                rec["cam_edge"] = np.round(o[-4:], 2).tolist()
                rec["d_cam_edge"] = [np.round(fut[k, -4:], 2).tolist() for k in (4, 9, H - 1)]
            steps.append(rec)
            o, r, term, trunc, info = env.step(a_s)
            done = term or trunc
        runs.append(dict(seed=sd, outcome=info["outcome"], hz=env.control_hz, steps=steps))
        print(f"seed {sd}: {len(steps)} steps, outcome {info['outcome']}")
    OUT.write_text(json.dumps(dict(model=a.name, scenario=a.scenario, horizon=H, runs=runs,
                                   note="tof in cm (clipped at 50); grid = 4x4 zones relative to the calibrated desk "
                                        "(0 = desk, 1 = 10 cm lower, 3 = drop); d_* = the dream generated at that step")))
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
