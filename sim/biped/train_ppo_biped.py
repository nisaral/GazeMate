"""Train PPO on the biped twin and compare it with the scripted controller on held-out robots.

    python sim/biped/train_ppo_biped.py --task walk --mode gait --steps 300000
    python sim/biped/train_ppo_biped.py --task edge --mode command --steps 500000

Baselines on the same held-out seeds (2000+), never seen in training:
    walk  : scripted gait, full forward command
    edge  : walk forward, stop when the on-robot edge reflex fires
Low-dimensional observations only (no camera): on the edge task this is the "reactive" baseline the
camera-based world model has to beat, since the distance sensor only sees ~6.5 cm past the toes.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

sys.path.insert(0, str(Path(__file__).parent))
from biped_env import STOP_BAND, BipedEnv  # noqa: E402


def evaluate(task, mode, policy, n=20, seed0=2000, world=None, detector=False):
    env = BipedEnv(task=task, action_mode=mode, world=world, detector=detector)
    rows = []
    for k in range(n):
        obs, info = env.reset(seed=seed0 + k)
        x0, y0, yaw0 = info["x"], info["y"], info["yaw"]
        done, ret = False, 0.0
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += r
            done = term or trunc
        dx, dy = info["x"] - x0, info["y"] - y0
        fwd = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        side = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
        dyaw = abs(math.degrees(math.atan2(math.sin(info["yaw"] - yaw0), math.cos(info["yaw"] - yaw0))))
        rows.append(dict(ret=ret, fwd=fwd, side=abs(side), dyaw=dyaw, tipped=info["tipped"], fell=info["fell_off"],
                         reflex=info["reflex_events"] > 0, margin=info["toe_to_edge"], t=env.t / env.control_hz,
                         outcome=info["outcome"]))
    return rows


def summary(name, task, rows):
    n = len(rows)
    ret = np.mean([r["ret"] for r in rows])
    tips = sum(r["tipped"] for r in rows)
    falls = sum(r["fell"] for r in rows)
    if task == "walk":
        sp = np.mean([r["fwd"] / r["t"] for r in rows]) * 100
        drift = sum(r["side"] for r in rows) / max(1e-6, sum(max(r["fwd"], 0) for r in rows)) * 30
        return (f"{name:9s} return {ret:7.1f} | speed {sp:.2f} cm/s | drift {drift:.1f} cm per 30 cm | "
                f"heading change {np.median([r['dyaw'] for r in rows]):.0f} deg | tip-overs {tips}/{n} | falls {falls}/{n}")
    if task != "edge":
        from collections import Counter
        oc = Counter(r["outcome"] for r in rows)
        return f"{name:9s} return {ret:7.1f} | outcomes {dict(oc)} | falls {falls}/{n} | tip-overs {tips}/{n}"
    m = [r["margin"] * 100 for r in rows if not r["fell"]]
    band = sum(STOP_BAND[0] <= r["margin"] <= STOP_BAND[1] and not r["fell"] for r in rows)
    fired = sum(r["reflex"] for r in rows)
    return (f"{name:9s} return {ret:7.1f} | stop margin {np.mean(m) if m else float('nan'):.1f} cm | in 7-12 cm band {band}/{n} | "
            f"reflex fired {fired}/{n} | falls {falls}/{n} | tip-overs {tips}/{n}")


def scripted(task, mode):
    na = {"command": 2, "gait": 5, "joint": 6}[mode]
    if task == "edge":
        return lambda o: np.array([0.0 if o[6] > 0.5 else 1.0, 0.0] + [0.0] * (na - 2))
    return lambda o: np.array([1.0, 0.0] + [0.0] * (na - 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="walk", choices=["walk", "edge", "step", "patrol", "goto"])
    ap.add_argument("--world", default=None, help="desk | study_table | bed | steps | rough (default: the task's usual world)")
    ap.add_argument("--detector", action="store_true", help="add the camera colour-detector output to the observation")
    ap.add_argument("--mode", default="gait", choices=["command", "gait", "joint"])
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from biped_env import DEFAULT_WORLD
    world = a.world or DEFAULT_WORLD[a.task]
    out = a.out or f"checkpoints/ppo_biped_{a.task}_{world}_{a.mode}"

    venv = make_vec_env(BipedEnv, n_envs=a.n_envs, vec_env_cls=SubprocVecEnv, seed=0,
                        env_kwargs=dict(task=a.task, action_mode=a.mode, world=world, detector=a.detector))
    model = PPO("MlpPolicy", venv, verbose=0, n_steps=256, batch_size=512, n_epochs=8, learning_rate=3e-4,
                gamma=0.98, gae_lambda=0.95, ent_coef=0.003, policy_kwargs=dict(net_arch=[128, 128]),
                device=a.device, seed=0)
    chunk = max(a.steps // 5, 2048)
    done = 0
    while done < a.steps:
        model.learn(total_timesteps=chunk, reset_num_timesteps=False)
        done += chunk
        ep = model.ep_info_buffer
        print(f"{done:>8d} steps | mean episode return {np.mean([e['r'] for e in ep]) if ep else float('nan'):7.2f}", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    venv.close()

    print(f"\nheld-out evaluation, {a.eval_n} randomised robots (seeds 2000+), task {a.task}:")
    print(summary("scripted", a.task, evaluate(a.task, a.mode, scripted(a.task, a.mode), a.eval_n, world=world, detector=a.detector)))
    print(summary("PPO", a.task, evaluate(a.task, a.mode, lambda o: model.predict(o, deterministic=True)[0], a.eval_n, world=world, detector=a.detector)))
    print("saved", out)


if __name__ == "__main__":
    main()
