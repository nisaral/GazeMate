"""Collect (image, action, reward) episodes from the sim for world-model training.

Behaviour mix: 50% PPO (noisy, with random-action bursts) so the target is often in view,
25% PD, 25% smooth random walk. Also stores per-frame target labels (visible, u, v) - used only as
auxiliary training targets so the latent must encode the (tiny, ~10 px) target; never at test time.
Images are rendered from the robot's own camera at 48x64 (keeps the 4:3 aspect of the real cam).

Usage: python world_model/collect.py --episodes 300 --out data/sim_episodes.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from gazemate_env import GazeMateEnv  # noqa: E402
from pid_baseline import PDController  # noqa: E402

IMG_H, IMG_W = 48, 64


def make_env(seed=0):
    env = GazeMateEnv(render_mode="rgb_array", render_size=(IMG_H, IMG_W))
    env.reset(seed=seed)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--ppo", default=str(ROOT / "checkpoints/ppo_gazemate_v2.zip"))
    ap.add_argument("--out", default=str(ROOT / "data/sim_episodes.npz"))
    args = ap.parse_args()

    ppo = None
    if Path(args.ppo).exists():
        from stable_baselines3 import PPO
        ppo = PPO.load(args.ppo, device="cpu")

    env = make_env()
    rng = np.random.default_rng(0)
    imgs, acts, rews, firsts, labels = [], [], [], [], []
    for ep in range(args.episodes):
        env.difficulty = float(rng.uniform(0.3, 1.0))
        obs, _ = env.reset(seed=ep)
        mode = [0, 1, 2, 2][ep % 4] if ppo else ep % 2   # 0 random, 1 PD, 2 PPO
        pd = PDController()
        a_prev = np.zeros(2)
        done, first = False, True
        img = env.render()
        while not done:
            if mode == 0:  # smooth random walk in action space
                a = np.clip(0.7 * a_prev + 0.5 * rng.normal(size=2), -1, 1)
            elif mode == 1:
                a = np.clip(pd(obs) + 0.2 * rng.normal(size=2), -1, 1)
            else:
                a = ppo.predict(obs, deterministic=True)[0] + 0.3 * rng.normal(size=2)
                if rng.random() < 0.1:   # occasional random action: lose and re-find the target
                    a = rng.uniform(-1, 1, 2)
                a = np.clip(a, -1, 1)
            lab = np.array([obs[2], obs[0], obs[1]], np.float32)   # visible, u, v of image_t
            obs, r, term, trunc, _ = env.step(a)
            # store (image_t, action_t, reward_t+1) -> model learns p(image_t+1 | history)
            imgs.append(img); acts.append(a.astype(np.float32)); rews.append(r); firsts.append(first)
            labels.append(lab)
            img = env.render()
            a_prev, first = a, False
            done = term or trunc
        if (ep + 1) % 25 == 0:
            print(f"episode {ep + 1}/{args.episodes}  frames {len(imgs)}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, images=np.stack(imgs), actions=np.stack(acts),
                        rewards=np.array(rews, np.float32), firsts=np.array(firsts),
                        labels=np.stack(labels))
    print("saved", args.out, np.stack(imgs).shape)


if __name__ == "__main__":
    main()
