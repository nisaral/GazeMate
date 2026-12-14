"""GPU physics (MuJoCo MJX): tune the walking gait on thousands of randomised robots at once.

The CPU simulator runs 4-8 robots in parallel; on a Kaggle T4, MJX runs ~2000. That makes it cheap to tune the gait
for robustness rather than for one lucky robot: every candidate gait is scored on many robots with different weights,
servo stiffness and speed, and foot friction, and the score is a low percentile, not the mean.

    python sim/biped/mjx_gait.py --pop 64 --robots 32 --iters 30            # GPU (Kaggle job mjx-gait)
    python sim/biped/mjx_gait.py --pop 4 --robots 2 --iters 1 --seconds 2   # CPU smoke test
    python sim/biped/mjx_gait.py --robot biped_plus ...                     # Biped+ (knees)
Writes sim/biped/gait_mjx_<robot>.json and checkpoints/mcu/mjx_gait_<robot>.json, then checks the winner in the CPU
simulator (the reference physics) against the current tuned gait, so a gait only counts if it holds up there too.

The gait maths is a line-by-line JAX port of sim/biped/gait.py (walking straight, reflexes off: flat open desk).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]

KEYS = ["period", "hip_amp", "ankle_amp", "ankle_phase"]
SPACE = dict(period=(0.55, 1.2), hip_amp=(0.25, 0.75), ankle_amp=(0.12, 0.40), ankle_phase=(-2.4, -0.8))
KNEE_KEYS = ["knee_crouch", "knee_lift", "knee_lean"]
KNEE_SPACE = dict(knee_crouch=(-0.2, 0.35), knee_lift=(0.0, 0.4), knee_lean=(-1.0, 1.0))


def start_state(robot):
    """Settled standing pose from the CPU simulator (same spawn logic), plus the model and its nominal values."""
    import mujoco
    from biped_env import BipedEnv
    env = BipedEnv(task="walk", world="desk", robot=robot, randomize=False, obs_mode="mcu", action_mode="residual",
                   edge_reflex=False, world_params=dict(desk_x=1.6, desk_y=1.6))
    env.reset(seed=0)
    return env, env.model, env.data.qpos.copy(), env.data.qvel.copy()


def rollout_fn(m_cpu, qpos0, qvel0, nj, seconds, knees, torso_id, joint_qadr, knee_side=1.0):
    import jax
    import jax.numpy as jnp
    from mujoco import mjx
    mx = mjx.put_model(m_cpu)
    dt, sub = 0.02, int(round(0.02 / m_cpu.opt.timestep))
    T = int(seconds / dt)
    base_mass, base_gain, base_force, base_fric = (jnp.asarray(m_cpu.body_mass), jnp.asarray(m_cpu.actuator_gainprm),
                                                   jnp.asarray(m_cpu.actuator_forcerange), jnp.asarray(m_cpu.geom_friction))
    qa = jnp.asarray(joint_qadr)

    def one(g, rnd):
        """g: gait params vector; rnd: [mass, kp, torque, friction, servo speed] factors for this robot."""
        period, hip_amp, ankle_amp, ankle_phase = g[0], g[1], g[2], g[3]
        model = mx.replace(body_mass=base_mass.at[torso_id].multiply(rnd[0]),
                           actuator_gainprm=base_gain.at[:, 0].multiply(rnd[1]),
                           actuator_biasprm=mx.actuator_biasprm.at[:, 1].set(-base_gain[:, 0] * rnd[1]),
                           actuator_forcerange=base_force * rnd[2],
                           geom_friction=base_fric.at[:, 0].multiply(rnd[3]))
        d = mjx.make_data(model).replace(qpos=jnp.asarray(qpos0), qvel=jnp.asarray(qvel0))
        d = mjx.forward(model, d)
        speed = 10.5 * rnd[4]

        def tick(carry, _):
            d, phase, act, slew, pitch_f, tipped = carry
            qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
            roll = jnp.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
            pitch = jnp.arcsin(jnp.clip(2 * (qw * qy - qz * qx), -1, 1))
            act = act + (1.0 - act) * jnp.minimum(1.0, dt / 0.6)
            phase = (phase + 2 * jnp.pi * dt / period) % (2 * jnp.pi)
            s_hip, s_ank = jnp.sin(phase), jnp.sin(phase + ankle_phase)
            q = [hip_amp * act * s_hip, hip_amp * act * s_hip, ankle_amp * act * s_ank, ankle_amp * act * s_ank]
            if knees:
                crouch, lift, lean = g[4], g[5], g[6]
                pitch_f = pitch_f + (pitch - pitch_f) * jnp.minimum(1.0, dt / 0.3)
                base = crouch + jnp.clip(lean * pitch_f, -0.35, 0.35)
                q += [base + lift * act * jnp.maximum(0.0, -knee_side * s_ank),
                      base + lift * act * jnp.maximum(0.0, knee_side * s_ank)]
            tgt = jnp.stack(q)
            slew = slew + jnp.clip(tgt - slew, -speed * dt, speed * dt)   # servo slew limit (gait.py -> servo.py)
            d = d.replace(ctrl=slew)
            d = jax.lax.fori_loop(0, sub, lambda _, dd: mjx.step(model, dd), d)
            tipped = jnp.maximum(tipped, (jnp.abs(roll) > 0.61) | (jnp.abs(pitch) > 0.61))
            return (d, phase, act, slew, pitch_f, tipped), None

        init = (d, jnp.float32(0), jnp.float32(0), jnp.zeros(nj), jnp.float32(0), jnp.bool_(False))
        (d, *_rest), _ = jax.lax.scan(tick, init, None, length=T)
        tipped = _rest[-1]
        fwd, lat = d.qpos[0] - qpos0[0], d.qpos[1] - qpos0[1]        # robots start facing +x (yaw ~0)
        return fwd, lat, tipped

    return jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, 0)), in_axes=(0, None))), T * dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="biped", choices=["biped", "biped_plus"])
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--robots", type=int, default=32)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--check-n", type=int, default=20, help="CPU-simulator check of the winner (episodes per world)")
    a = ap.parse_args()
    import jax
    print("JAX devices:", jax.devices(), flush=True)
    knees = a.robot == "biped_plus"
    keys = KEYS + (KNEE_KEYS if knees else [])
    space = dict(SPACE, **(KNEE_SPACE if knees else {}))
    lo, hi = np.array([space[k][0] for k in keys]), np.array([space[k][1] for k in keys])
    from gait import GAIT_DEFAULTS
    import biped_env as BE
    cur = dict(GAIT_DEFAULTS, **BE.tuned_gait())
    if knees and (HERE / "gait_plus.json").exists():
        cur.update(json.loads((HERE / "gait_plus.json").read_text()))
    env, m, qpos0, qvel0 = start_state(a.robot)
    # start yaw: rotate so the robot faces +x (spawn yaw is randomised in the CPU sim)
    yaw = 2 * math.atan2(qpos0[6], qpos0[3])
    run, secs = rollout_fn(m, qpos0, qvel0, env.nj, a.seconds, knees, env.torso_id, env.joint_qadr, float(cur.get("knee_side", 1.0)))
    rng = np.random.default_rng(0)
    R = np.stack([rng.uniform(0.9, 1.15, a.robots), rng.uniform(0.8, 1.2, a.robots), rng.uniform(0.8, 1.1, a.robots),
                  rng.uniform(0.8, 1.2, a.robots), rng.uniform(8 / 10.5, 11 / 10.5, a.robots)], 1).astype(np.float32)
    mu = np.clip(np.array([cur[k] for k in keys], float), lo, hi)       # start the search at the current gait
    sd = (hi - lo) / 4

    def score(G):
        fwd, lat, tip = run(np.asarray(G, np.float32), R)
        fwd, lat, tip = np.asarray(fwd), np.asarray(lat), np.asarray(tip)
        c, s_ = math.cos(yaw), math.sin(yaw)
        prog = (fwd * c + lat * s_) / secs * 100                       # cm/s along the start heading
        drift = np.abs(-fwd * s_ + lat * c) / secs * 100
        per_robot = prog - 0.5 * drift - 8.0 * tip
        return np.percentile(per_robot, 20, axis=1), prog.mean(1), tip.mean(1)   # robust: the worst-ish fifth

    t0 = time.time()
    base, bprog, btip = score(mu[None])
    print(f"current gait: robust score {base[0]:.2f}, mean speed {bprog[0]:.2f} cm/s, tipped {btip[0]:.0%} ({time.time() - t0:.0f} s incl. compile)", flush=True)
    best, best_s = mu.copy(), float(base[0])
    for it in range(a.iters):
        G = np.clip(mu + sd * rng.standard_normal((a.pop, len(keys))), lo, hi)
        G[0] = best
        S, P, Tp = score(G)
        el = G[np.argsort(-S)[: max(4, a.pop // 8)]]
        mu, sd = el.mean(0), el.std(0) + 0.01 * (hi - lo)
        if S.max() > best_s:
            best_s, best = float(S.max()), G[int(S.argmax())].copy()
        print(f"iter {it + 1}/{a.iters}: best robust {best_s:.2f}  " + " ".join(f"{k}={v:.3f}" for k, v in zip(keys, best)) +
              f"  ({a.pop * a.robots} robots, {time.time() - t0:.0f} s)", flush=True)
    found = dict(zip(keys, map(float, best)))
    # check in the CPU simulator (reference physics), against the current gait
    from biped_env import BipedEnv
    def cpu_eval(gp, world, n):
        sp, tips = [], 0
        for k in range(n):
            e = BipedEnv(task="walk", world=world, robot=a.robot, gait_params=gp, obs_mode="mcu", action_mode="residual", episode_s=12,
                         world_params=dict(desk_x=1.6, desk_y=1.6) if world == "desk" else None)
            o, i = e.reset(seed=7000 + k)
            x0, y0, y0w = i["x"], i["y"], i["yaw"]
            done = False
            while not done:
                o, r, te, tr, i = e.step(np.zeros(4)); done = te or tr
            sp.append(((i["x"] - x0) * math.cos(y0w) + (i["y"] - y0) * math.sin(y0w)) / (e.t / 10) * 100)
            tips += int(i["tipped"] or i["fell_off"])
        return round(float(np.mean(sp)), 2), tips
    rep = dict(robot=a.robot, found=found, robust_score=round(best_s, 3), robust_score_current=round(float(base[0]), 3),
               robots_per_gait=a.robots, population=a.pop, iters=a.iters, seconds=a.seconds, minutes=round((time.time() - t0) / 60, 1), cpu_check={})
    for world in ("desk", "rough", "room"):
        new = cpu_eval(dict(cur, **found), world, a.check_n)
        old = cpu_eval(cur, world, a.check_n)
        rep["cpu_check"][world] = dict(new_speed_cm_s=new[0], new_tips=new[1], current_speed_cm_s=old[0], current_tips=old[1])
        print(f"CPU check {world:6s}: new {new[0]:5.2f} cm/s, {new[1]}/{a.check_n} tips | current {old[0]:5.2f} cm/s, {old[1]}/{a.check_n} tips", flush=True)
    out = ROOT / "checkpoints" / "mcu"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"mjx_gait_{a.robot}.json").write_text(json.dumps(rep, indent=1))
    (HERE / f"gait_mjx_{a.robot}.json").write_text(json.dumps(found, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
