"""Residual PPO: a small MLP (default 64x64) that corrects the tuned gait, trained on all no-laptop scenarios at once.

Zero output = the plain gait, so even an untrained policy walks. Heavy randomisation comes from the env (mass, friction,
per-servo strength, backlash, offsets) on every episode.

    python sim/biped/mcu/ppo_res.py --grid --steps 1000000 --n-envs 8
Writes checkpoints/mcu/ppo_res_<sensor>.npz, firmware/policies/policy_ppo_res_<sensor>.h, and a json report.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402
import export as X  # noqa: E402
from distill import save_actor  # noqa: E402

ROOT = HERE.parents[2]
CK, FW = ROOT / "checkpoints" / "mcu", ROOT / "firmware" / "policies"


def ppo_actor(model):
    """SB3 MlpPolicy (ELU, separate actor net) -> layer list; the deterministic mean action (clip to [-1, 1] on the robot, as the env does)."""
    p = model.policy
    seq = list(p.mlp_extractor.policy_net) + [p.action_net]
    mods = []
    for m in seq:
        mods.append(m)
    actor = X.actor_from_torch(nn.Sequential(*mods), np.zeros(p.observation_space.shape[0], np.float32),
                               np.ones(p.observation_space.shape[0], np.float32), out_act="none")
    return actor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--eval-n", type=int, default=10)
    a = ap.parse_args()
    tag = "grid" if a.grid else "beam"
    CK.mkdir(parents=True, exist_ok=True); FW.mkdir(parents=True, exist_ok=True)
    venv = make_vec_env(K.MixEnv, n_envs=a.n_envs, vec_env_cls=SubprocVecEnv, seed=0, env_kwargs=dict(grid=a.grid))
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, n_epochs=8, learning_rate=3e-4, gamma=0.98, gae_lambda=0.95,
                ent_coef=0.002, clip_range=0.2, policy_kwargs=dict(net_arch=dict(pi=[a.hidden, a.hidden], vf=[128, 128]),
                                                                    activation_fn=nn.ELU, log_std_init=-1.0), verbose=0, seed=0, device="cpu")
    t0, done, chunk = time.time(), 0, max(a.steps // 10, 4096)
    while done < a.steps:
        model.learn(chunk, reset_num_timesteps=False)
        done += chunk
        ep = model.ep_info_buffer
        print(f"{done:>9d} steps | episode return {np.mean([e['r'] for e in ep]) if ep else float('nan'):7.2f} | {time.time() - t0:.0f} s", flush=True)
    venv.close()
    model.save(CK / f"ppo_res_{tag}_sb3")
    actor = ppo_actor(model)
    save_actor(actor, CK / f"ppo_res_{tag}.npz")
    env = K.make_env(K.SID[0], a.grid)
    calib = []
    for k in range(20):
        o, _ = env.reset(seed=k)
        for _ in range(30):
            calib.append(o)
            o, *_ = env.step(np.clip(X.fp32_forward(actor, o), -1, 1))
    q = X.quantize(actor, np.asarray(calib))
    h = X.write_header(q, FW / f"policy_ppo_res_{tag}.h", "policy", note=f"residual PPO, {tag} sensor (clip outputs to [-1,1])")
    i8a = X.Int8Actor(q)
    fp = K.evaluate(lambda o: np.clip(X.fp32_forward(actor, o), -1, 1), a.grid, a.eval_n)
    i8 = K.evaluate(lambda o: np.clip(i8a(o), -1, 1), a.grid, a.eval_n)
    rep = dict(method="ppo_res", sensor=tag, steps=a.steps, cost=X.cost(actor), c_parity=X.c_parity(q, h, np.asarray(calib)[:300]),
               fp32={k: v["headline"] for k, v in fp.items()}, int8={k: v["headline"] for k, v in i8.items()},
               score_fp32=K.score(fp), score_int8=K.score(i8), minutes=round((time.time() - t0) / 60, 1))
    (CK / f"ppo_res_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
