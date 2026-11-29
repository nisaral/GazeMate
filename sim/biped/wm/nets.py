"""World-model families for the GazeMate biped, at a size that trains on a laptop GPU (RTX 4050, 6 GB) or a Kaggle/Colab T4.

All take a 64x64 robot-camera frame + 17 proprio values (IMU, gait state, servo targets, ...), commands a = (v, w),
and a task id (walk, edge, step, patrol, goto).

    Dreamer  RSSM with memory: GRU deterministic state + 32x16 categorical stochastic state (DreamerV3 style),
             pixel decoder, reward / fail / value / label heads, KL balancing with free nats.
    TDMPC    TD-MPC2-style decoder-free latent model: SimNorm latent, latent dynamics, reward / fail heads, an
             expectile value learned by TD from the logs, latent consistency loss. No pixels are reconstructed.
    JEPA     joint-embedding predictive architecture: online encoder + EMA target encoder, an action-conditioned
             predictor that predicts *future embeddings* (cosine loss), VICReg variance/covariance against
             collapse. Cost heads read stop-gradient latents, so the representation stays self-supervised.
    WAM      tiny world action model: a causal transformer over the last 4 steps that outputs an action chunk
             (next 5 commands) AND the embeddings of the next 5 frames, trained by imitation of the privileged
             teacher. `world_weight=0` gives the no-world ablation (a plain imitation policy).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_TASKS, PROP, ACT, LAB = 5, 17, 2, 6


def mlp(i, h, o, n=2, act=nn.SiLU, ln=True):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if ln else []) + [act()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


class Encoder(nn.Module):
    """64x64x3 frame + proprio -> embedding."""
    def __init__(self, out=512):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),     # 32
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),    # 16
            nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),   # 8
            nn.Conv2d(128, 256, 4, 2, 1), nn.SiLU(),  # 4
            nn.Flatten())
        self.prop = nn.Sequential(nn.Linear(PROP, 64), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(256 * 16 + 64, out), nn.LayerNorm(out), nn.SiLU())

    def forward(self, img, prop):          # img: (..., 64, 64, 3) uint8 or float in [0,1]
        sh = img.shape[:-3]
        x = img.reshape(-1, *img.shape[-3:]).permute(0, 3, 1, 2).float()
        if x.max() > 1.5:
            x = x / 255.0
        h = self.cnn(x - 0.5)
        return self.out(torch.cat([h, self.prop(prop.reshape(-1, PROP))], -1)).reshape(*sh, -1)


class Decoder(nn.Module):
    def __init__(self, inp):
        super().__init__()
        self.fc = nn.Linear(inp, 256 * 16)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(32, 3, 4, 2, 1))
        self.prop = mlp(inp, 256, PROP, 1)

    def forward(self, f):
        sh = f.shape[:-1]
        x = self.net(self.fc(f.reshape(-1, f.shape[-1])).reshape(-1, 256, 4, 4)) + 0.5
        return x.permute(0, 2, 3, 1).reshape(*sh, 64, 64, 3), self.prop(f).reshape(*sh, PROP)


class Heads(nn.Module):
    """reward (per task), fail logit, value (per task), privileged labels (aux / evaluation)."""
    def __init__(self, inp, act_in=False):
        super().__init__()
        a = ACT if act_in else 0
        self.reward = mlp(inp + a, 256, N_TASKS)
        self.fail = mlp(inp + a, 256, 1)
        self.value = mlp(inp, 256, N_TASKS)
        self.label = mlp(inp, 256, LAB)

    @staticmethod
    def pick(x, task):
        return x.gather(-1, task.unsqueeze(-1)).squeeze(-1)


# ------------------------------------------------------------------ Dreamer (RSSM)
class Dreamer(nn.Module):
    kind = "dreamer"

    def __init__(self, deter=512, groups=32, classes=16, embed=512):
        super().__init__()
        self.deter, self.G, self.C = deter, groups, classes
        self.stoch = groups * classes
        self.enc = Encoder(embed)
        self.task_emb = nn.Embedding(N_TASKS, 16)
        self.img_in = nn.Sequential(nn.Linear(self.stoch + ACT + 16, deter), nn.LayerNorm(deter), nn.SiLU())
        self.gru = nn.GRUCell(deter, deter)
        self.prior_net = mlp(deter, 512, self.stoch, 1)
        self.post_net = mlp(deter + embed, 512, self.stoch, 1)
        self.feat = deter + self.stoch
        self.dec = Decoder(self.feat)
        self.heads = Heads(self.feat)

    def _dist(self, logits):
        lg = logits.reshape(*logits.shape[:-1], self.G, self.C)
        p = 0.99 * F.softmax(lg, -1) + 0.01 / self.C              # 1% unimix (DreamerV3)
        return p

    def _sample(self, p):
        idx = torch.multinomial(p.reshape(-1, self.C), 1).reshape(p.shape[:-1])
        oh = F.one_hot(idx, self.C).float()
        return (oh + p - p.detach()).reshape(*p.shape[:-2], self.stoch)   # straight-through

    def initial(self, B, dev):
        return torch.zeros(B, self.deter, device=dev), torch.zeros(B, self.stoch, device=dev)

    def img_step(self, h, z, a, task):
        h = self.gru(self.img_in(torch.cat([z, a, self.task_emb(task)], -1)), h)
        p = self._dist(self.prior_net(h))
        return h, p

    def obs_step(self, h, z, a, task, e):
        h, prior = self.img_step(h, z, a, task)
        post = self._dist(self.post_net(torch.cat([h, e], -1)))
        return h, self._sample(post), prior, post

    def loss(self, b):
        img, prop, act, task = b["frame"], b["prop"], b["action"], b["task"]
        B, L = act.shape[:2]
        e = self.enc(img, prop)
        h, z = self.initial(B, act.device)
        a_prev = torch.zeros(B, ACT, device=act.device)
        feats, kl_dyn, kl_rep = [], 0, 0
        for t in range(L):
            h, z, prior, post = self.obs_step(h, z, a_prev, task[:, t], e[:, t])
            lp, lq = torch.log(prior), torch.log(post)
            kd = (post.detach() * (lq.detach() - lp)).sum(-1).sum(-1)    # train prior towards posterior
            kr = (post * (lq - lp.detach())).sum(-1).sum(-1)             # regularise posterior
            kl_dyn = kl_dyn + torch.clamp(kd, min=1.0).mean()
            kl_rep = kl_rep + torch.clamp(kr, min=1.0).mean()
            feats.append(torch.cat([h, z], -1))
            a_prev = act[:, t]
        f = torch.stack(feats, 1)
        rec, prec = self.dec(f)
        x = img.float() / 255.0
        L_img = ((rec - x) ** 2).sum((-1, -2, -3)).mean() / 100.0
        L_prop = ((prec - prop) ** 2).sum(-1).mean()
        H = self.heads
        L_rew = F.mse_loss(H.pick(H.reward(f), task), symlog(b["reward"]))
        L_fail = F.binary_cross_entropy_with_logits(H.fail(f).squeeze(-1), b["fail_soon"], pos_weight=torch.tensor(8.0, device=f.device))
        L_val = F.mse_loss(H.pick(H.value(f), task), symlog(b["ret"]))
        L_lab = F.mse_loss(H.label(f), b["label"])
        loss = L_img + L_prop + L_rew + L_fail + 0.5 * L_val + 2 * L_lab + 0.5 * kl_dyn / L + 0.1 * kl_rep / L
        return loss, dict(img=L_img.item(), rew=L_rew.item(), fail=L_fail.item(), lab=L_lab.item(), kl=(kl_dyn / L).item())

    # --- planning interface ---
    @torch.no_grad()
    def filter(self, state, img, prop, a_prev, task):
        h, z = state if state is not None else self.initial(1, img.device)
        e = self.enc(img[None], prop[None])
        h, z, _, _ = self.obs_step(h, z, a_prev[None], task[None], e)
        return (h, z)

    @torch.no_grad()
    def imagine(self, state, actions, task):            # actions: (N, H, 2)
        h, z = state
        N, Hn = actions.shape[:2]
        h, z = h.expand(N, -1).contiguous(), z.expand(N, -1).contiguous()
        t = task.expand(N)
        rews, fails = [], []
        for k in range(Hn):
            h, p = self.img_step(h, z, actions[:, k], t)
            z = self._sample(p)
            f = torch.cat([h, z], -1)
            rews.append(self.heads.pick(self.heads.reward(f), t))
            fails.append(torch.sigmoid(self.heads.fail(f).squeeze(-1)))
        f = torch.cat([h, z], -1)
        return torch.stack(rews, 1), torch.stack(fails, 1), self.heads.pick(self.heads.value(f), t)

    @torch.no_grad()
    def labels_now(self, state):
        return self.heads.label(torch.cat(state, -1))


# ------------------------------------------------------------------ TD-MPC2 (decoder-free)
def simnorm(x, g=8):
    sh = x.shape
    return F.softmax(x.reshape(*sh[:-1], -1, g), -1).reshape(sh)


class TDMPC(nn.Module):
    kind = "tdmpc"

    def __init__(self, latent=512, embed=512):
        super().__init__()
        self.enc = Encoder(embed)
        self.to_z = nn.Linear(embed, latent)
        self.task_emb = nn.Embedding(N_TASKS, 16)
        self.dyn = mlp(latent + ACT + 16, 512, latent)
        self.heads = Heads(latent, act_in=True)
        self.v2 = mlp(latent, 256, N_TASKS)                       # second value head (min of two)
        self.target = None

    def encode(self, img, prop):
        return simnorm(self.to_z(self.enc(img, prop)))

    def step(self, z, a, task):
        return simnorm(self.dyn(torch.cat([z, a, self.task_emb(task)], -1)))

    def make_target(self):
        import copy
        self.target = copy.deepcopy(self).requires_grad_(False)
        self.target.target = None

    def ema(self, tau=0.01):
        with torch.no_grad():
            for p, q in zip(self.parameters(), self.target.parameters()):
                q.lerp_(p, tau)

    def loss(self, b, H=5, gamma=0.97, expectile=0.7):
        img, prop, act, task = b["frame"], b["prop"], b["action"], b["task"]
        z_all = self.encode(img, prop)
        with torch.no_grad():
            zt_all = self.target.encode(img, prop)
        z = z_all[:, 0]
        L_cons, L_rew, L_fail = 0, 0, 0
        Hh = self.heads
        for k in range(H):
            a = act[:, k]
            za = torch.cat([z, a], -1)
            L_rew = L_rew + 0.5 ** k * F.mse_loss(Hh.pick(Hh.reward(za), task[:, k]), symlog(b["reward"][:, k]))
            L_fail = L_fail + 0.5 ** k * F.binary_cross_entropy_with_logits(Hh.fail(za).squeeze(-1), b["fail_soon"][:, k],
                                                                            pos_weight=torch.tensor(8.0, device=z.device))
            z = self.step(z, a, task[:, k])
            L_cons = L_cons + 0.5 ** k * F.mse_loss(z, zt_all[:, k + 1])
        # expectile TD value from the logs (IQL-style: estimates better-than-average returns of the behaviour)
        zc, zn = z_all[:, :-1], zt_all[:, 1:]
        with torch.no_grad():
            vn = torch.minimum(self.target.heads.value(zn), self.target.v2(zn))
            tgt = symlog(b["reward"][:, :-1]).unsqueeze(-1) + gamma * (1 - b["terminal"][:, :-1].float()).unsqueeze(-1) * vn
        L_val = 0
        for vh in (self.heads.value(zc), self.v2(zc)):
            d = (tgt - vh).gather(-1, task[:, :-1].unsqueeze(-1))
            w = torch.where(d > 0, expectile, 1 - expectile)
            L_val = L_val + (w * d ** 2).mean()
        L_lab = F.mse_loss(Hh.label(z_all), b["label"])
        loss = 20 * L_cons / H + L_rew / H + L_fail / H + 0.5 * L_val + 2 * L_lab
        return loss, dict(cons=(L_cons / H).item(), rew=(L_rew / H).item(), fail=(L_fail / H).item(), val=L_val.item(), lab=L_lab.item())

    @torch.no_grad()
    def filter(self, state, img, prop, a_prev, task):
        return self.encode(img[None], prop[None])

    @torch.no_grad()
    def imagine(self, z, actions, task):
        N, Hn = actions.shape[:2]
        z = z.expand(N, -1)
        t = task.expand(N)
        rews, fails = [], []
        for k in range(Hn):
            za = torch.cat([z, actions[:, k]], -1)
            rews.append(self.heads.pick(self.heads.reward(za), t))
            fails.append(torch.sigmoid(self.heads.fail(za).squeeze(-1)))
            z = self.step(z, actions[:, k], t)
        v = torch.minimum(self.heads.pick(self.heads.value(z), t), self.heads.pick(self.v2(z), t))
        return torch.stack(rews, 1), torch.stack(fails, 1), v

    @torch.no_grad()
    def labels_now(self, z):
        return self.heads.label(z)


# ------------------------------------------------------------------ JEPA
class JEPA(nn.Module):
    kind = "jepa"

    def __init__(self, latent=512):
        super().__init__()
        self.enc = Encoder(latent)
        self.task_emb = nn.Embedding(N_TASKS, 16)
        self.pred = mlp(latent + ACT + 16, 1024, latent, 3)
        self.heads = Heads(latent, act_in=True)
        self.target = None

    def make_target(self):
        import copy
        self.target = copy.deepcopy(self.enc).requires_grad_(False)

    def ema(self, tau=0.005):
        with torch.no_grad():
            for p, q in zip(self.enc.parameters(), self.target.parameters()):
                q.lerp_(p, tau)

    def step(self, s, a, task):
        return s + self.pred(torch.cat([s, a, self.task_emb(task)], -1))     # residual predictor

    def loss(self, b, H=8):
        img, prop, act, task = b["frame"], b["prop"], b["action"], b["task"]
        s_all = self.enc(img, prop)
        with torch.no_grad():
            tg = self.target(img, prop)
        s = s_all[:, 0]
        L_pred, preds = 0, [s]
        for k in range(H):
            s = self.step(s, act[:, k], task[:, k])
            preds.append(s)
            L_pred = L_pred + (1 - F.cosine_similarity(s, tg[:, k + 1], dim=-1)).mean()
        # VICReg variance + covariance on online embeddings (prevents collapse to a constant)
        x = s_all.reshape(-1, s_all.shape[-1])
        x = x - x.mean(0)
        std = torch.sqrt(x.var(0) + 1e-4)
        L_var = F.relu(1 - std).mean()
        cov = (x.T @ x) / (x.shape[0] - 1)
        L_cov = (cov - torch.diag(torch.diag(cov))).pow(2).sum() / x.shape[1]
        # heads on stop-gradient latents: encoded AND predicted, so imagination is scored by calibrated heads
        P = torch.stack(preds, 1).detach()                    # (B, H+1, D) aligned with steps 0..H
        Hh = self.heads
        tk = task[:, :H + 1]
        za = torch.cat([P[:, :H], act[:, :H]], -1)
        L_rew = F.mse_loss(Hh.pick(Hh.reward(za), tk[:, :H]), symlog(b["reward"][:, :H]))
        L_fail = F.binary_cross_entropy_with_logits(Hh.fail(za).squeeze(-1), b["fail_soon"][:, :H], pos_weight=torch.tensor(8.0, device=s.device))
        L_val = F.mse_loss(Hh.pick(Hh.value(P), tk), symlog(b["ret"][:, :H + 1]))
        L_lab = F.mse_loss(Hh.label(P), b["label"][:, :H + 1])
        loss = L_pred / H + 25 * L_var + 0.04 * L_cov + L_rew + L_fail + 0.5 * L_val + 2 * L_lab
        return loss, dict(pred=(L_pred / H).item(), var=L_var.item(), rew=L_rew.item(), fail=L_fail.item(), lab=L_lab.item())

    @torch.no_grad()
    def filter(self, state, img, prop, a_prev, task):
        return self.enc(img[None], prop[None])

    @torch.no_grad()
    def imagine(self, s, actions, task):
        N, Hn = actions.shape[:2]
        s = s.expand(N, -1)
        t = task.expand(N)
        rews, fails = [], []
        for k in range(Hn):
            sa = torch.cat([s, actions[:, k]], -1)
            rews.append(self.heads.pick(self.heads.reward(sa), t))
            fails.append(torch.sigmoid(self.heads.fail(sa).squeeze(-1)))
            s = self.step(s, actions[:, k], t)
        return torch.stack(rews, 1), torch.stack(fails, 1), self.heads.pick(self.heads.value(s), t)

    @torch.no_grad()
    def labels_now(self, s):
        return self.heads.label(s)


# ------------------------------------------------------------------ World action model
class WAM(nn.Module):
    kind = "wam"

    def __init__(self, d=256, K=4, chunk=5, world_weight=1.0):
        super().__init__()
        self.K, self.chunk, self.world_weight = K, chunk, world_weight
        self.enc = Encoder(d)
        self.task_emb = nn.Embedding(N_TASKS, d)
        self.act_emb = nn.Linear(ACT, d)
        self.pos = nn.Parameter(torch.zeros(1, K + 1, d))
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, 4)
        self.act_head = mlp(d, 256, chunk * ACT)
        self.world_head = mlp(d + chunk * ACT, 512, chunk * d)    # future embeddings, given its own action chunk
        self.target = None

    def make_target(self):
        import copy
        self.target = copy.deepcopy(self.enc).requires_grad_(False)

    def ema(self, tau=0.005):
        with torch.no_grad():
            for p, q in zip(self.enc.parameters(), self.target.parameters()):
                q.lerp_(p, tau)

    def forward(self, img, prop, prev_act, task):        # img: (B, K, 64,64,3), prev_act: (B, K, 2)
        x = self.enc(img, prop) + self.act_emb(prev_act)
        tok = torch.cat([self.task_emb(task)[:, None], x], 1) + self.pos
        mask = torch.triu(torch.ones(tok.shape[1], tok.shape[1], device=tok.device, dtype=torch.bool), 1)
        h = self.tf(tok, mask=mask)[:, -1]
        chunk = torch.tanh(self.act_head(h)).reshape(-1, self.chunk, ACT)
        fut = self.world_head(torch.cat([h, chunk.detach().reshape(-1, self.chunk * ACT)], -1)).reshape(-1, self.chunk, h.shape[-1])
        return chunk, fut

    def loss(self, b):
        K, C = self.K, self.chunk
        img, prop, act, task = b["frame"], b["prop"], b["action"], b["task"]
        prev = torch.cat([torch.zeros_like(act[:, :1]), act[:, :K - 1]], 1)
        chunk, fut = self(img[:, :K], prop[:, :K], prev, task[:, K - 1])
        L_act = F.mse_loss(chunk, act[:, K - 1:K - 1 + C])
        with torch.no_grad():
            tg = self.target(img[:, K:K + C], prop[:, K:K + C])
        L_world = (1 - F.cosine_similarity(fut, tg, dim=-1)).mean()
        loss = L_act + self.world_weight * L_world
        return loss, dict(act=L_act.item(), world=L_world.item())
