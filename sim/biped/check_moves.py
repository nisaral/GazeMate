"""Score the scripted moves and turn-by-angle (moves.py) in the simulator, on randomised robots.

For every move: tip-overs, how far the robot wanders (cm) and how much it rotates (deg) while it should stay put.
For every turn: the heading error at the end, measured both from the integrated gyro (what the robot thinks) and from
the true body yaw, and how long it took. Runs MK 3.1 and Biped+.

    python sim/biped/check_moves.py --n 20 --procs 4       # writes checkpoints/mcu/moves_check.json
"""
import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE.parents[1] / "checkpoints" / "mcu" / "moves_check.json"
TURNS = {"turn+90": 90.0, "turn-90": -90.0, "turn180": 180.0}


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def trial(job):
    robot, what, seed, kw = job
    from biped_env import BipedEnv
    import moves as M
    env = BipedEnv(task="walk", world="desk", robot=robot, randomize=True, obs_mode="mcu", action_mode="residual",
                   world_params=dict(desk_x=1.6, desk_y=1.6))
    env.reset(seed=seed)
    m, d, g = env.model, env.data, env.gait
    dt = 1.0 / env.gait_hz
    sub = max(1, int(round(dt / m.opt.timestep)))
    x0, y0 = float(d.qpos[0]), float(d.qpos[1])
    yaw0 = env._sense()["yaw"]
    heading, t, tipped = 0.0, 0.0, False
    q = [d.qpos[i] for i in env.joint_qadr]
    mp, tr = M.MovePlayer(g.p), M.Turner(**kw)
    if what in TURNS:
        tr.start(math.radians(TURNS[what]), 0.0)
    else:
        mp.start(what, q)
    settle = 0.0
    while t < 25.0:
        s = env._sense()
        heading += M.yaw_rate(s["gyro"], s["roll"], s["pitch"]) * dt   # as the firmware does
        if max(abs(s["roll"]), abs(s["pitch"])) > g.p["fall_rad"]:
            tipped = True
            break
        if what in TURNS:
            w = tr.step(dt, heading)
            q = g.step(dt, 0.0, w, s["roll"], s["pitch"], s["tof"])
            if q is None:
                tipped = True
                break
            if not tr.on:
                settle += dt
                if settle > 1.5:                          # the gait has faded out and the robot is standing
                    break
        else:
            out = mp.step(dt, s["roll"], s["pitch"])
            if out is None:
                if mp.aborted:
                    tipped = True
                    break
                settle += dt
                out = q
                if settle > 1.0:
                    break
            q = out
        d.ctrl[:] = env.servo.apply(list(q), dt)
        for _ in range(sub):
            mujoco.mj_step(m, d)
        t += dt
    s = env._sense()
    true_turn = math.degrees(_wrap(s["yaw"] - yaw0))
    r = dict(robot=robot, what=what, seed=seed, kw=kw, tipped=tipped, t=round(t, 2),
             drift_cm=round(100 * math.hypot(float(d.qpos[0]) - x0, float(d.qpos[1]) - y0), 1), turn_deg=round(true_turn, 1))
    if what in TURNS:
        want = TURNS[what]
        r["err_true_deg"] = round(math.degrees(_wrap(math.radians(true_turn - want))), 1)
        r["err_gyro_deg"] = round(math.degrees(_wrap(heading - math.radians(want))), 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--coast", default="", help="comma list: also score turns with these Turner.coast values")
    a = ap.parse_args()
    import moves as M
    whats = M.MOVE_NAMES + list(TURNS)
    jobs = [(r, w, 7000 + k, {}) for r in ("biped", "biped_plus") for w in whats for k in range(a.n)]
    sweep = [float(c) for c in a.coast.split(",") if c]
    jobs += [(r, w, 7000 + k, dict(coast=c)) for c in sweep for r in ("biped", "biped_plus") for w in TURNS for k in range(a.n)]
    with Pool(a.procs) as p:
        rows = p.map(trial, jobs, chunksize=1)
    summary = []
    for kw in [{}] + [dict(coast=c) for c in sweep]:
        for r in ("biped", "biped_plus"):
            for w in (whats if not kw else list(TURNS)):
                R = [x for x in rows if x["robot"] == r and x["what"] == w and x["kw"] == kw]
                ok = [x for x in R if not x["tipped"]]
                s = dict(robot=r, what=w, **kw, n=len(R), tipped=len(R) - len(ok),
                         drift_cm=round(float(np.median([x["drift_cm"] for x in ok])), 1) if ok else None,
                         turn_deg=round(float(np.median([abs(x["turn_deg"]) for x in ok])), 1) if ok else None)
                if w in TURNS and ok:
                    s.update(err_true_deg=round(float(np.median([abs(x["err_true_deg"]) for x in ok])), 1),
                             err_true_p90=round(float(np.percentile([abs(x["err_true_deg"]) for x in ok], 90)), 1),
                             err_gyro_deg=round(float(np.median([abs(x["err_gyro_deg"]) for x in ok])), 1),
                             seconds=round(float(np.median([x["t"] for x in ok])), 1))
                summary.append(s)
                print(s, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(summary=summary, runs=rows), indent=1))


if __name__ == "__main__":
    main()
