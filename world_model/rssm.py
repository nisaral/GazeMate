"""Compact Dreamer-style world model (RSSM) for GazeMate.

  encoder   e_t = Enc(image_t)
  deter     h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}])
  prior     p(z_t | h_t)                -> used for imagination (no image)
  posterior q(z_t | h_t, e_t)           -> used when a real image is available
  decoder   image_t ~ Dec(h_t, z_t)
  reward    r_t ~ R(h_t, z_t)

Stochastic state is a Gaussian (dim 32), deterministic state 256. Images 48x64x3.

v2 fixes (v1 planner was no better than random):
  * the target is ~10 px of 3072 -> plain pixel MSE ignores it. An auxiliary head predicts
    (visible, u, v) from the latent (sim labels, training only) and reconstruction error is
    up-weighted around the target, so the state is forced to carry it.
  * KL balancing (DreamerV2, alpha 0.8) trains the prior harder -> better imagination.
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
        self.aux = mlp(deter + stoch, 3)      # [visible logit, u, v] of the current frame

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
    @staticmethod
    def _kl_balanced(post, prior, alpha=0.8):
        sg = lambda d: Independent(Normal(d.base_dist.loc.detach(), d.base_dist.scale.detach()), 1)  # noqa: E731
        return alpha * kl_divergence(sg(post), prior) + (1 - alpha) * kl_divergence(post, sg(prior))

    @staticmethod
    def target_weight(labels, H, W, radius=0.12, boost=30.0, device=None):
        """(N,3) labels -> (N,1,H,W) pixel weights: 1 everywhere, 1+boost near a visible target."""
        ys = torch.linspace(1, -1, H, device=device).view(1, H, 1)   # v is up-positive
        xs = torch.linspace(-1, 1, W, device=device).view(1, 1, W)
        vis, u, v = labels[:, 0:1, None], labels[:, 1:2, None], labels[:, 2:3, None]
        d2 = (xs - u) ** 2 + ((ys - v) * H / W) ** 2
        return (1 + boost * vis * (d2 < radius ** 2).float()).unsqueeze(1)

    def loss(self, images, actions, rewards, firsts, labels=None, free_nats=1.0, kl_scale=1.0):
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
            kls.append(self._kl_balanced(post, prior))
            feats.append(torch.cat([h, z], -1))
            a_prev = actions[:, t]
        feat = torch.stack(feats, 1)                          # (B,T,F)
        recon = self.dec(feat.flatten(0, 1)).view_as(x)
        err = F.mse_loss(recon, x, reduction="none")
        info = {}
        aux_loss = torch.zeros((), device=x.device)
        if labels is not None:
            H, W = x.shape[-2:]
            w = self.target_weight(labels.flatten(0, 1), H, W, device=x.device).view(B, T, 1, H, W)
            err = err * w
            ap = self.aux(feat)
            vis = labels[..., 0]
            bce = F.binary_cross_entropy_with_logits(ap[..., 0], vis)
            uv = ((ap[..., 1:] - labels[..., 1:]) ** 2).sum(-1)
            uv = (uv * vis).sum() / vis.sum().clamp(min=1)
            aux_loss = bce + uv
            info["vis_acc"] = ((ap[..., 0] > 0).float() == vis).float().mean().item()
            info["uv_err"] = uv.sqrt().item()
        rec_loss = err.sum((-3, -2, -1)).mean()
        # reward for action[t] is predicted from the NEXT state; imagine it with the prior
        h2, z2, _ = self.img_step(feat[..., :self.deter].flatten(0, 1),
                                  feat[..., self.deter:].flatten(0, 1), actions.flatten(0, 1))
        r_pred = self.rew(torch.cat([h2, z2], -1)).view(B, T)
        rew_loss = F.mse_loss(r_pred, rewards)
        kl = torch.stack(kls, 1).mean()
        kl_loss = torch.clamp(kl, min=free_nats)
        total = rec_loss + 10.0 * rew_loss + kl_scale * kl_loss + 50.0 * aux_loss
        info.update(recon=rec_loss.item(), reward=rew_loss.item(), kl=kl.item())
        return total, info, recon
