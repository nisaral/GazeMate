"""Portable PPO policy files.

SB3 .zip checkpoints pickle NumPy objects, so a model saved with NumPy 2 can't be loaded on
systems with NumPy 1.x (e.g. Ubuntu 24.04 / ROS 2 Jazzy). For deployment we export only the
policy network's weights (plain torch tensors) and rebuild the network from known spaces.

  python sim2real/policy_io.py checkpoints/ppo_gazemate_v2.zip      # -> checkpoints/ppo_gazemate_v2.pt
"""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

OBS_SPACE = gym.spaces.Box(-4, 4, (10,), np.float32)
ACT_SPACE = gym.spaces.Box(-1, 1, (2,), np.float32)


def export(zip_path, out_path=None):
    from stable_baselines3 import PPO
    model = PPO.load(zip_path, device="cpu")
    out = Path(out_path or Path(zip_path).with_suffix(".pt"))
    torch.save({"state_dict": model.policy.state_dict(),
                "net_arch": model.policy.net_arch}, out)
    return out


def load_policy(path):
    """Returns a function obs(np.ndarray) -> action(np.ndarray). Accepts .pt (portable) or .zip."""
    path = Path(path)
    if path.suffix == ".zip":
        from stable_baselines3 import PPO
        model = PPO.load(path, device="cpu")
        return lambda o: model.predict(o, deterministic=True)[0]
    from stable_baselines3.common.policies import ActorCriticPolicy
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    pol = ActorCriticPolicy(OBS_SPACE, ACT_SPACE, lambda _: 0.0, net_arch=ckpt["net_arch"])
    pol.load_state_dict(ckpt["state_dict"])
    pol.eval()
    return lambda o: pol.predict(o, deterministic=True)[0]


if __name__ == "__main__":
    print("exported", export(sys.argv[1]))
