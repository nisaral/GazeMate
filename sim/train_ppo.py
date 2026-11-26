"""Train PPO on the GazeMate env and compare with a random baseline.
Usage: python sim/train_ppo.py --steps 200000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

sys.path.insert(0, str(Path(__file__).parent))
from gazemate_env import GazeMateEnv  # noqa: E402


def evaluate(env, policy, episodes=10):
    rets, vis = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=1000 + ep)
        done, ret, seen = False, 0.0, []
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += r
            seen.append(info["visible"])
            done = term or trunc
        rets.append(ret)
        vis.append(np.mean(seen))
    return float(np.mean(rets)), float(np.mean(vis))


class Curriculum(BaseCallback):
    """Ramp env difficulty 0 -> 1 over the first `ramp` fraction of training."""

    def __init__(self, total, ramp=0.6):
        super().__init__()
        self.total, self.ramp = total, ramp

    def _on_step(self):
        d = min(1.0, self.num_timesteps / (self.total * self.ramp))
        self.training_env.set_attr("difficulty", d)
        self.logger.record("curriculum/difficulty", d)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--out", default="checkpoints/ppo_gazemate")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--n-envs", type=int, default=8)
    args = ap.parse_args()

    venv = make_vec_env(GazeMateEnv, n_envs=args.n_envs, vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", venv, verbose=1, n_steps=512, batch_size=1024,
                learning_rate=3e-4, gamma=0.97, ent_coef=0.005, device=args.device)
    model.learn(total_timesteps=args.steps, callback=Curriculum(args.steps))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)

    env = GazeMateEnv()
    r_rand, v_rand = evaluate(env, lambda o: env.action_space.sample())
    r_ppo, v_ppo = evaluate(env, lambda o: model.predict(o, deterministic=True)[0])
    print(f"random: return {r_rand:7.2f}  target visible {v_rand:.0%}")
    print(f"PPO   : return {r_ppo:7.2f}  target visible {v_ppo:.0%}")


if __name__ == "__main__":
    main()
