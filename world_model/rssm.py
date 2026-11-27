"""Compact Dreamer-style world model (RSSM) for GazeMate.

  encoder   e_t = Enc(image_t)
  deter     h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}])
  prior     p(z_t | h_t)                -> used for imagination (no image)
  posterior q(z_t | h_t, e_t)           -> used when a real image is available
  decoder   image_t ~ Dec(h_t, z_t)
  reward    r_t ~ R(h_t, z_t)

Stochastic state is a Gaussian (dim 32), deterministic state 256. Images 48x64x3.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence, Independent

IMG_H, IMG_W = 48, 64


class Encoder(nn.Module):
    def __init__(self, out=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),    # 24x32
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),   # 12x16
            nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),  # 6x8
            nn.Conv2d(128, 128, 4, 2, 1), nn.SiLU(), # 3x4
            nn.Flatten(), nn.Linear(128 * 3 * 4, out))

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, inp):
        super().__init__()
        self.fc = nn.Linear(inp, 128 * 3 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1))

    def forward(self, f):
        return self.net(self.fc(f).view(-1, 128, 3, 4))


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class RSSM(nn.Module):
    def __init__(self, act_dim=2, deter=256, stoch=32, embed=256):
        super().__init__()
        self.deter, self.stoch = deter, stoch
        self.enc = Encoder(embed)
        self.inp = nn.Sequential(nn.Linear(stoch + act_dim, deter), nn.SiLU())
        self.gru = nn.GRUCell(deter, deter)
        self.prior_net = mlp(deter, 2 * stoch)
        self.post_net = mlp(deter + embed, 2 * stoch)
        self.dec = Decoder(deter + stoch)
        self.rew = mlp(deter + stoch, 1)

    # --- helpers ---
    @staticmethod
    def _dist(stats):
        mean, std = stats.chunk(2, -1)
        return Independent(Normal(mean, F.softplus(std) + 0.1), 1)

    def init_state(self, b, device):
        return torch.zeros(b, self.deter, device=device), torch.zeros(b, self.stoch, device=device)

    def img_step(self, h, z, a):
        """Imagine one step forward (prior). Returns h', z', prior dist."""
        h = self.gru(self.inp(torch.cat([z, a], -1)), h)
        prior = self._dist(self.prior_net(h))
        return h, prior.rsample(), prior

    def obs_step(self, h, z, a, embed):
        """One step with a real observation (posterior)."""
        h, _, prior = self.img_step(h, z, a)
        post = self._dist(self.post_net(torch.cat([h, embed], -1)))
        return h, post.rsample(), prior, post

    @staticmethod
    def preprocess(img_uint8):
        """(..., H, W, 3) uint8 -> (..., 3, H, W) float in [-0.5, 0.5]."""
        x = img_uint8.float() / 255.0 - 0.5
        return x.movedim(-1, -3)

    # --- training loss over sequences ---
    def loss(self, images, actions, rewards, firsts, free_nats=1.0, kl_scale=1.0):
        """images (B,T,H,W,3) uint8; actions (B,T,2); rewards (B,T); firsts (B,T) bool.
        Convention: action[t] taken after seeing image[t]; reward[t] = reward after action[t]."""
        B, T = actions.shape[:2]
        x = self.preprocess(images)
        embed = self.enc(x.flatten(0, 1)).view(B, T, -1)
        h, z = self.init_state(B, x.device)
        a_prev = torch.zeros_like(actions[:, 0])
        feats, kls = [], []
        for t in range(T):
            m = (~firsts[:, t]).float().unsqueeze(-1)       # reset state at episode starts
            h, z, a_prev = h * m, z * m, a_prev * m
            h, z, prior, post = self.obs_step(h, z, a_prev, embed[:, t])
            kls.append(kl_divergence(post, prior))
            feats.append(torch.cat([h, z], -1))
            a_prev = actions[:, t]
        feat = torch.stack(feats, 1)                          # (B,T,F)
        recon = self.dec(feat.flatten(0, 1)).view_as(x)
        rec_loss = F.mse_loss(recon, x, reduction="none").sum((-3, -2, -1)).mean()
        # reward for action[t] is predicted from the NEXT state; imagine it with the prior
        h2, z2, _ = self.img_step(feat[..., :self.deter].flatten(0, 1),
                                  feat[..., self.deter:].flatten(0, 1), actions.flatten(0, 1))
        r_pred = self.rew(torch.cat([h2, z2], -1)).view(B, T)
        rew_loss = F.mse_loss(r_pred, rewards)
        kl = torch.stack(kls, 1).mean()
        kl_loss = torch.clamp(kl, min=free_nats)
        total = rec_loss + 10.0 * rew_loss + kl_scale * kl_loss
        return total, {"recon": rec_loss.item(), "reward": rew_loss.item(), "kl": kl.item()}, recon
