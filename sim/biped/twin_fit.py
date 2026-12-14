"""Fit the simulator to YOUR robot from its twin test (robot page -> Record -> Twin test -> Download).

The robot runs a fixed 22 s script (stand, step each ankle and hip, walk 6 s) and logs its IMU at 50 Hz. This script
runs the identical script in the simulator and searches the servo and body parameters (servo speed, gear play,
stiffness, strength, foot friction; mass from your kitchen scale) until the simulated IMU traces match the real ones.

    python sim/biped/twin_fit.py gazemate_twin.json            # writes sim/biped/robot_calib.json
    python sim/biped/twin_fit.py --selftest                    # fake a robot with known values, check they come back
Then train against your robot:  set GAZEMATE_CALIB=sim/biped/robot_calib.json  (every BipedEnv picks it up)

What the test can and can't pin down (self-check, --selftest, fake robot with known values): stiffness (kp_scale) and
foot friction come back within ~6 % of their range, strength (torque_scale) within ~25 %; servo speed and gear play are
only weakly visible to a 50 Hz IMU. The fitted file centres training on what was measured; the rest stays randomised.

Keep TWIN_SCRIPT in step with TwinScript in firmware/gazemate_walker/logger.h.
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

# (start s, end s, joint stepped or -1, step rad, walk v) -- same as firmware TwinScript
TWIN_SCRIPT = [(0, 2, -1, 0, 0), (2, 5, 2, 0.25, 0), (5, 8, 3, 0.25, 0), (8, 11, 0, 0.30, 0), (11, 14, 1, 0.30, 0),
               (14, 20, -1, 0, 1.0), (20, 22, -1, 0, 0), (22, 25, 4, 0.25, 0), (25, 28, 5, 0.25, 0)]
HZ = 50
SPACE = dict(servo_speed_rad_s=(5.0, 13.0), backlash_deg=(0.0, 5.0), kp_scale=(0.5, 1.5), torque_scale=(0.5, 1.3),
             friction_scale=(0.6, 1.4))
SIGNALS = ("roll", "pitch", "gx", "gy", "gz")


def script_end(nq):
    return float(TWIN_SCRIPT[8 if nq > 4 else 6][1])


def script_at(t, nq):
    q, v = [0.0] * nq, 0.0
    lim = 9 if nq > 4 else 7
    for k, (t0, t1, j, amp, vv) in enumerate(TWIN_SCRIPT[:lim]):
        if t0 <= t < t1:
            if 0 <= j < nq and t - t0 < 1.5:
                q[j] = amp
            return q, vv, k + 1
    return q, 0.0, 0


def simulate(params, robot="biped", seed=0):
    """Run the twin script in the simulator with these parameters; returns {signal: array at 50 Hz, phase: array}."""
    from biped_env import BipedEnv
    env = BipedEnv(task="walk", world="desk", robot=robot, randomize=False, obs_mode="mcu", action_mode="residual",
                   edge_reflex=False, world_params=dict(desk_x=1.6, desk_y=1.6))
    env.reset(seed=seed)
    m, d, nom = env.model, env.data, env.nom
    m.body_mass[env.torso_id] = nom["mass"][env.torso_id] * params.get("mass_scale", 1.0)
    m.body_inertia[env.torso_id] = nom["inertia"][env.torso_id] * params.get("mass_scale", 1.0)
    m.geom_friction[:, 0] = nom["friction"][:, 0] * params["friction_scale"]
    kp = nom["gain"] * params["kp_scale"]
    m.actuator_gainprm[:, 0] = kp
    m.actuator_biasprm[:, 1] = -kp
    m.actuator_forcerange[:] = nom["force"] * params["torque_scale"]
    env.servo.speed = params["servo_speed_rad_s"]
    env.servo.backlash = [math.radians(params["backlash_deg"])] * env.nj
    dt = 1.0 / HZ
    sub = max(1, int(round(dt / m.opt.timestep)))
    out = {k: [] for k in SIGNALS + ("phase",)}
    t, t_end = 0.0, script_end(env.nj)
    while t < t_end - 1e-9:
        s = env._sense()
        q, v, ph = script_at(t, env.nj)
        if v > 0:
            g = env.gait.step(dt, v, 0.0, s["roll"], s["pitch"], None)
            q = list(g) if g is not None else [d.qpos[i] for i in env.joint_qadr]
        d.ctrl[:] = env.servo.apply(q, dt)
        for _ in range(sub):
            mujoco.mj_step(m, d)
        for k, val in zip(SIGNALS, (s["roll"], s["pitch"], *s["gyro"])):
            out[k].append(float(val))
        out["phase"].append(ph)
        t += dt
    return {k: np.asarray(v) for k, v in out.items()}


def load_real(path):
    d = json.loads(Path(path).read_text())
    cols = d["cols"]
    R = np.asarray(d["rows"], dtype=float)
    ix = {c: i for i, c in enumerate(cols)}
    tw = R[R[:, ix["phase"]] > 0]
    if len(tw) < 100:
        raise SystemExit("This file has no twin test in it (phase column is 0). Run 'Twin test' on the robot page.")
    t = (tw[:, ix["ms"]] - tw[0, ix["ms"]]) / 1000.0
    nq = 6 if d.get("robot") == "biped_plus" else 4
    grid = np.arange(0, script_end(nq), 1.0 / HZ)
    real = {k: np.interp(grid, t, tw[:, ix[k]]) for k in SIGNALS}
    real["phase"] = np.interp(grid, t, tw[:, ix["phase"]]).round()
    return real, d


def _smooth(x, k=5):
    return np.convolve(x, np.ones(k) / k, mode="same")


def loss(sim, real):
    """Step phases (stand, ankle and hip steps, settle) are deterministic: compare the smoothed traces sample by
    sample. The walk is chaotic step to step: compare its statistics (spread of tilt, turn rate and mean drift,
    step rhythm). Each term is scaled by the real signal's spread."""
    n = min(len(sim["roll"]), len(real["roll"]))
    ph = real["phase"][:n]
    walk, still = ph == 6, (ph > 0) & (ph != 6)
    tot, terms = 0.0, 0
    for k in SIGNALS:
        a, b = _smooth(sim[k][:n]), _smooth(real[k][:n])
        sd = max(np.std(b[still]), 1e-3)
        tot += float(np.mean(((a[still] - b[still]) / sd) ** 2)); terms += 1
        if walk.any():
            wa, wb = sim[k][:n][walk], real[k][:n][walk]
            sw = max(np.std(wb), 1e-3)
            tot += 2.0 * (((np.std(wa) - np.std(wb)) / sw) ** 2 + ((np.mean(wa) - np.mean(wb)) / sw) ** 2)
            fa, fb = np.abs(np.fft.rfft(wa - wa.mean())), np.abs(np.fft.rfft(wb - wb.mean()))   # step rhythm
            tot += float(np.sum((fa / (fa.sum() + 1e-9) - fb / (fb.sum() + 1e-9)) ** 2)) * 50
            terms += 3
    return tot / terms


def _eval(args):
    p, real, robot = args
    try:
        return loss(simulate(p, robot), real)
    except Exception:                       # a parameter set that blows up the physics just scores badly
        return 1e9


def mass_scale_for(mass_g, robot):
    """Torso mass factor that makes the simulated robot weigh what the kitchen scale said."""
    from biped_env import BipedEnv
    env = BipedEnv(task="walk", world="desk", robot=robot, randomize=False)
    env.reset(seed=0)
    total = float(env.model.body_mass[1:].sum())
    world_bodies = sum(float(env.model.body_mass[b]) for b in range(1, env.model.nbody) if env.model.body_rootid[b] != env.model.body_rootid[env.torso_id])
    robot_mass = total - world_bodies
    torso = float(env.nom["mass"][env.torso_id])
    return float(np.clip((mass_g / 1000.0 - (robot_mass - torso)) / torso, 0.5, 2.0)), robot_mass


def fit(real, robot, mass_scale, iters=8, pop=24, procs=6, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(SPACE)
    lo, hi = np.array([SPACE[k][0] for k in keys]), np.array([SPACE[k][1] for k in keys])
    mu, sd = (lo + hi) / 2, (hi - lo) / 3
    best, best_l = None, 1e18
    with Pool(procs) as pool:
        for it in range(iters):                                  # cross-entropy method
            X = np.clip(mu + sd * rng.standard_normal((pop, len(keys))), lo, hi)
            P = [dict(zip(keys, map(float, x)), mass_scale=mass_scale) for x in X]
            L = np.array(pool.map(_eval, [(p, real, robot) for p in P]))
            el = X[np.argsort(L)[: max(4, pop // 4)]]
            mu, sd = el.mean(0), el.std(0) + 1e-3 * (hi - lo)
            if L.min() < best_l:
                best_l, best = float(L.min()), P[int(L.argmin())]
            print(f"  iter {it + 1}/{iters}: best loss {best_l:.3f}  " +
                  "  ".join(f"{k}={best[k]:.2f}" for k in keys), flush=True)
    return best, best_l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", help="twin-test JSON downloaded from the robot page")
    ap.add_argument("--selftest", action="store_true", help="fake a robot with known parameters and recover them")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", default=str(HERE / "robot_calib.json"))
    a = ap.parse_args()
    if a.selftest:
        truth = dict(servo_speed_rad_s=7.5, backlash_deg=3.0, kp_scale=0.8, torque_scale=0.85, friction_scale=1.1, mass_scale=1.1)
        print("fake robot:", truth)
        real = simulate(truth, "biped", seed=1)
        robot, ms = "biped", truth["mass_scale"]
    else:
        if not a.log:
            raise SystemExit("give the twin-test JSON, or --selftest")
        real, meta = load_real(a.log)
        robot = "biped_plus" if meta.get("robot") == "biped_plus" else "biped"
        ms = 1.0
        if meta.get("mass_g"):
            ms, rm = mass_scale_for(meta["mass_g"], robot)
            print(f"robot weighs {meta['mass_g']:.0f} g (sim nominal {rm * 1000:.0f} g): torso mass x{ms:.2f}")
    base = loss(simulate(dict(servo_speed_rad_s=10.5, backlash_deg=2.0, kp_scale=1, torque_scale=1, friction_scale=1, mass_scale=ms), robot), real)
    print(f"generic simulator: loss {base:.3f}")
    best, bl = fit(real, robot, ms, a.iters, a.pop, a.procs)
    best = {k: round(v, 4) for k, v in best.items()}
    rep = dict(best, robot=robot, loss=round(bl, 4), loss_generic=round(base, 4),
               note="Load with GAZEMATE_CALIB=<this file>; BipedEnv then randomises +-5 % around these values.")
    if a.selftest:
        rep["truth"] = truth
        errs = {k: abs(best[k] - truth[k]) / (SPACE[k][1] - SPACE[k][0]) for k in SPACE}
        rep["error_fraction_of_range"] = {k: round(v, 3) for k, v in errs.items()}
        print("recovered vs truth (error as a fraction of the search range):", rep["error_fraction_of_range"])
        a.out = str(HERE / "robot_calib_selftest.json")
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"loss {base:.3f} -> {bl:.3f}; wrote {a.out}")


if __name__ == "__main__":
    main()
