"""Find working oscillator-gait parameters for the biped in simulation.

Searches servo mounting signs, ankle phase, amplitudes and period, then keeps the gait that walks
fastest forward without tipping over, scored on several randomised robots (mass, friction, servo
backlash and offsets) so it does not depend on one lucky model.

Usage:
    python sim/biped/tune_gait.py                 # search, write sim/biped/gait_params.json
    python sim/biped/tune_gait.py --check         # just evaluate the saved parameters
"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import model as bm  # noqa: E402
from gait import GAIT_DEFAULTS, GaitEngine  # noqa: E402
from servo import ServoBank  # noqa: E402

OUT = Path(__file__).with_name("gait_params.json")
CTRL_HZ = 50


def quat_rpy(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def walk_trial(gp, seed, seconds=15.0, world="desk"):
    """Walk straight on a big desk in the full env (per-servo randomisation, sensor noise, reflexes)."""
    from biped_env import BipedEnv
    env = BipedEnv(task="walk", world=world, gait_params=gp, episode_s=seconds)
    obs, info = env.reset(seed=seed)
    x0, y0, yaw0 = info["x"], info["y"], info["yaw"]
    sole = env.sole_sites
    air, lift, n, tilt = 0, 0.0, 0, 0.0
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(np.array([1.0, 0.0]))
        done = term or trunc
        if env.t > 20:
            h = [env.data.site_xpos[i][2] - env.sup0 for i in sole]
            lift = max(lift, max(h)); air += max(h) > 0.003; n += 1
            tilt = max(tilt, abs(info["roll"]))
    dx, dy = info["x"] - x0, info["y"] - y0
    fwd = dx * math.cos(yaw0) + dy * math.sin(yaw0)
    side = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
    dyaw = math.atan2(math.sin(info["yaw"] - yaw0), math.cos(info["yaw"] - yaw0))
    return dict(fwd=fwd, drift=side, yaw=dyaw, max_tilt=tilt, tipped=bool(info["tipped"] or info["fell_off"]),
                speed=fwd / seconds, lift=lift, air_frac=air / max(1, n))


def score(gp, robots, seeds):
    # 4 flat-desk robots + 2 on the bumpy mat: a gait that only works on flat wood is not kept
    res = [walk_trial(gp, s) for s in seeds[:4]] + [walk_trial(gp, s, seconds=10.0, world="rough") for s in seeds[4:]]
    tips = sum(x["tipped"] for x in res)
    sp = np.mean([x["speed"] for x in res])
    tilt = np.mean([x["max_tilt"] for x in res])
    air = np.mean([x["air_frac"] for x in res])
    # tip-overs dominate; a real step needs a foot in the air (no shuffling); then speed
    return (sp - 0.05 * tips - 0.02 * max(0.0, 0.4 - air)), res


def search(n_robots=6):
    robots = [None] * n_robots
    seeds = list(range(100, 100 + n_robots))
    best = None
    grid = itertools.product([(1, 1), (1, -1)],              # hip signs
                             [(1, 1), (1, -1)],              # ankle signs
                             [-math.pi / 2, math.pi / 2],    # ankle phase vs hips
                             [0.20, 0.30, 0.40],             # ankle amp
                             [0.25, 0.40, 0.52],             # hip amp
                             [0.7, 1.0])                     # period
    rows = []
    for hs, as_, ph, aa, ha, T in grid:
        gp = dict(GAIT_DEFAULTS, hip_sign=hs, ankle_sign=as_, ankle_phase=ph, ankle_amp=aa, hip_amp=ha, period=T)
        sc, res = score(gp, robots, seeds)
        rows.append((sc, gp, res))
        if best is None or sc > best[0]:
            best = (sc, gp, res)
            print(f"best so far {sc:+.4f}: hips {hs} ankles {as_} phase {ph:+.2f} A_ank {aa} A_hip {ha} T {T}"
                  f" -> {np.mean([r['speed'] for r in res]) * 100:.2f} cm/s, tips {sum(r['tipped'] for r in res)},"
                  f" foot in air {np.mean([r['air_frac'] for r in res]) * 100:.0f}%, lift {np.mean([r['lift'] for r in res]) * 1000:.1f} mm")
    # refine amplitudes and period around the best signs/phase. Hip amplitude is capped at 0.52 rad (30 deg, the
    # classic Otto value): beyond that the stance foot slips on a real desk more than the sim contact model shows,
    # and the torso (camera, edge beam) swings too far sideways every step.
    sc0, g0, _ = best
    print("refining around the best signs/phase ...")
    for aa, ha, T in itertools.product([0.12, 0.16, 0.20, 0.25, 0.30], [0.35, 0.44, 0.52], [0.8, 1.0, 1.2, 1.4]):
        gp = dict(g0, ankle_amp=aa, hip_amp=ha, period=T)
        sc, res = score(gp, robots, seeds)
        if sc > best[0]:
            best = (sc, gp, res)
            print(f"best so far {sc:+.4f}: A_ank {aa} A_hip {ha} T {T} -> {np.mean([r['speed'] for r in res]) * 100:.2f} cm/s,"
                  f" tips {sum(r['tipped'] for r in res)}, foot in air {np.mean([r['air_frac'] for r in res]) * 100:.0f}%")
    return best, rows


def report(gp, n=12, label=""):
    res = [walk_trial(gp, 500 + i) for i in range(n)]
    sp = np.array([r["speed"] for r in res]) * 100
    dr = np.array([abs(r["drift"]) for r in res]) * 100
    yw = np.degrees([abs(r["yaw"]) for r in res])
    tilt = np.degrees([r["max_tilt"] for r in res])
    tips = sum(r["tipped"] for r in res)
    air = np.mean([r["air_frac"] for r in res]) * 100
    lift = np.mean([r["lift"] for r in res]) * 1000
    print(f"{label}{n} randomised robots, 15 s at full walk command:")
    print(f"  speed {sp.mean():.2f} +- {sp.std():.2f} cm/s | sideways drift {dr.mean():.1f} cm | heading change {yw.mean():.0f} deg"
          f" | max body tilt {tilt.mean():.0f} deg | foot in air {air:.0f}% (max lift {lift:.1f} mm) | tip-overs {tips}/{n}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        gp = dict(GAIT_DEFAULTS, **json.loads(OUT.read_text()))
        report(gp)
        sys.exit()
    (sc, gp, _), rows = search()
    keep = {k: (list(v) if isinstance(v, tuple) else v) for k, v in gp.items()
            if k in ("period", "hip_amp", "ankle_amp", "ankle_phase", "hip_sign", "ankle_sign")}
    OUT.write_text(json.dumps(keep, indent=2))
    print("saved", OUT)
    report(gp, label="held-out check: ")
