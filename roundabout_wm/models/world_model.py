"""World model v1: a spatial RSSM-style model with an SVG-style learned prior, a kinematic ego and a decoder that
predicts only the other road users (green channel). Design: context doc section 3 / WORLD_MODEL_BRIEF.

Indexing (one window = n_cond + n_pred frames, 10 + 20 by default; act[i] moves frame i -> i+1; v[i] = speed at i):

    warm-up, i = 0 .. n_cond-1                       (observed frames)
        e_i  = Enc(frame_i)                                       256x8x8
        u_i  = P_e(e_i) + A(act[i-1], v[i-1])                     A-term is 0 for i = 0
        h_i  = Pred(h_{i-1}, u_i),  h_{-1} = 0
        loss : MSE(Dec(h_i), green_i)                             warm-up reconstruction

    rollout, i = n_cond-1 .. n_cond+n_pred-2, predicting frame i+1
        prior      p(z_i | h_i)                                   learned, per cell (8 channels x 8 x 8)
        posterior  q(z_i | h_i, e_{i+1})                          training / diagnostics only
        z_i        ~ q with prob 1-p, ~ p with prob p             z-dropout, per sample and step, whole grid
        u_i        = P_z(z_i) + A(act[i], v[i])
        h_{i+1}    = Pred(h_i, u_i)
        s_{i+1}    = Dec(h_{i+1})                                 green channel only, no residual
        loss : MSE(s_{i+1}, green_{i+1}) + beta * KL(q || p)

The action (with the ego speed) enters ONLY Pred, through A. It never enters the prior or the posterior.
Only h is autoregressive: decoded frames are never re-encoded, and the encoder only ever sees real frames.

Stop-gradient on prior samples (prior_sg, adopted Oct 23): on z-dropout steps that sample the prior,
    z = sg(mu_p) + sg(sigma_p) * eps
The forward value is unchanged, so Pred/Dec still learn to cope with prior samples, but the MSE no longer pushes
sigma_p -> 0 through the reparameterisation; the prior head is trained by the KL alone (as in SVG-LP).
--no-prior_sg turns it off for the ablation. It applies only to z_source="mix" (training); imagination is
unaffected because there the world model is frozen anyway.

Two-stage training (PPUU's warm start, Oct 24 / Nov 3):
    stage 1  deterministic=True: z is always 0, the prior/posterior heads are never run, there is no KL and no future
             frame is encoded. Every step is open loop in h, so MSE gives the conditional mean (blurry, but with the
             right expected amount of car) and exposure bias cannot arise.
    stage 2  a stochastic model initialised from stage 1 with `load_warm_start`: everything except the prior,
             posterior and P_z is copied, and P_z starts at ZERO, so at step 0 the stochastic model reproduces the
             deterministic one exactly and z can only add what the mean could not predict.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import build_encoder

GREEN = 1


@dataclass
class WMConfig:
    encoder: str = "cnn"
    n_cond: int = 10
    hidden: int = 256
    z_ch: int = 8               # latent channels per 6 m cell -> z is z_ch x 8 x 8 = 512 numbers
    z_global: int = 0           # > 0: PPUU-style 1-D z of this many numbers instead (pytorch-PPUU FwdCNN_VAE: heads
                                # on the flattened hidden state, z_expander = one Linear(nz -> whole hidden map));
                                # every number can act on every location. 0 = the spatial z above
    dropout: float = 0.1        # Dropout2d in Pred (input u, output h) and Dec; NOT in the encoder or the prior head
    p_zdrop: float = 0.5        # probability of sampling z from the prior on a training step
    p_openloop: float = 0.0     # probability that a whole training sequence uses prior z at EVERY step (as in
                                # validation and imagination); the rest use per-step z-dropout as above
    best_of: int = 1            # > 1 (with p_openloop > 0): each open-loop sequence is rolled out best_of times
                                # with independent prior samples and only the closest rollout (lowest MSE over the
                                # whole sequence) gets the MSE: a "variety" / winner-takes-all loss. Fading is still
                                # punished (a car lost in every sample is missed by the best one too) but averaging
                                # futures is no longer rewarded (a committed right sample beats a blurred mean)
    beta: float = 1e-6          # KL weight, relative to a per-pixel MEAN squared error
    prior_sg: bool = True       # stop-gradient on prior samples during z-dropout training
    deterministic: bool = False  # stage 1: z = 0 always, no prior/posterior, no KL
    transition: str = "gru"     # Pred: "gru" (ConvGRU, default) or "sum" (gate-free: h' = GroupNorm(h + f([h, u])))
    residual: bool = False      # PPUU-style: each decoded green frame = sigmoid(Dec(h) + previous green frame), so a
                                # car carries over unless the decoder removes it (pytorch-PPUU FwdCNN_VAE.forward)
    anchor_prior: float = 0.0   # weight of KL(prior || N(0, I)) in the loss: pins the latent's units (our prior is
                                # learned, so z's scale is otherwise free; PPUU's fixed N(0, I) prior pins it)
    reencode: bool = False      # PPUU-style: each rollout step also reads the CURRENT frame through the encoder
                                # (real road and ego channels, the model's own predicted green), so the model re-reads
                                # the cars it drew; needs the window's road/ego frames up to n_cond + n_pred - 1
    fixed_prior: bool = False   # PPUU's fwd-cnn-vae-fp: p(z) = N(0, I) whatever h is (the prior head is unused).
                                # Tests whether the learned, h-dependent prior is what loses cars in prior rollouts
    z_seq: int = 0              # > 0: ONE latent of this many numbers per sequence (sampled once, fed at every rollout
                                # step through a Linear expander), prior fixed N(0, I), posterior q(z | h_{n-1}, the
                                # encoded real frames at 1/4, 2/4, 3/4 and 4/4 of the horizon). No per-step z and no
                                # per-step z-dropout: training runs the same uncorrected 20-step rollout as imagination.
                                # --p_openloop then means: this share of sequences uses a prior sample instead
    logvar_min: float = -8.0
    logvar_max: float = 6.0
    diffusion_prior: dict | None = None  # DPConfig fields: the model then carries `dprior` (models/diffusion_prior.py)
                                # and prior_sample() draws z by DDIM from it instead of mu_p + sigma_p * eps. Training
                                # (train_wm.py) still uses the Gaussian head; the diffusion prior is trained on a
                                # frozen model by scripts/train_dprior.py, which writes the combined checkpoint
    dp_joint: bool = False      # JOINT training with the diffusion prior (needs diffusion_prior with schedule "vdm"):
                                # the ELBO's KL(q || p) = CE(q, p) - H(q) with CE the diffusion bound
                                # (DiffusionPrior.ce_bound), and z-dropout steps use diffusion-prior samples. The
                                # Gaussian prior head is then unused (no gradient); sigma_p analyses do not apply
    dp_post_anchor: float = 0.0  # dp_joint: weight of KL(q || N(0, I)), the latent-scale anchor that replaces
                                # anchor_prior (which regularised the Gaussian prior head)
    dp_train_steps: int = 8     # dp_joint: DDIM steps for the z-dropout prior samples during training
    prior_mu_res: int = 0      # > 0: a residual conv head of this width adds to the prior's mean (zero-initialised;
                               # E1-mu scaling). Off by default: the prior is the plain GaussHead.
    prior_lv_res: int = 0      # > 0: the same for the prior's log-variance (sigma head of its own)
    post_lookahead: int = 0     # > 0: the posterior at step i also reads frames i+2 .. i+1+K (K = this), as an
                                # EGO-MOTION-FREE summary: each future frame's road users (green) warped into the pose
                                # of frame i+1 (the logged ego poses, batch["ego_state"]), stacked as K channels (one per
                                # time offset) into a small conv encoder `look_enc` -> C x 8 x 8. So z can carry what
                                # other road users are about to do (a car about to start), which the next frame alone
                                # cannot show, without seeing the ego's own future motion (ego-centric frames shift
                                # with the ego; warping removes that). Without ego_state (evaluation code that runs the
                                # posterior), the summary is zeros
    # ---- arch="dino": DINO-WM-style model (models/dino_wm.py); the fields below are unused by arch="gru" ----------
    arch: str = "gru"           # "gru" = this file's ConvGRU model; "dino" = frozen DINOv2 + ViT predictor, no GRU
    dino: str = "dinov2_vits14"  # frozen backbone ("stub" = random frozen patch embedding, for tests)
    hist: int = 4               # frames the predictor attends over (0.8 s)
    pred_width: int = 384
    pred_depth: int = 6
    pred_heads: int = 6
    teacher_forcing: bool = True  # training: the buffer gets the TRUE next features after each step (DINO-WM)
    pix_weight: float = 0.0     # weight of the pixel loss on PREDICTED frames (gradient into the predictor)
    feat_weight: float = 1.0    # weight of the feature-prediction loss (0 when fine-tuning DINO)
    dino_size: int = 112        # DINO input size: 112 -> 8x8 patches; 224 -> 16x16, each 2x2 block stacked per cell
    dino_ft: int = 0            # fine-tune DINO's last N blocks (0 = frozen); needs feat_weight 0


# ---------------------------------------------------------------------------------------------------------------
class StickyDropout2d(nn.Module):
    """Dropout2d (drops whole channels of every cell) whose mask can be held fixed across calls.

    Normal training: a fresh mask on every call. Inside `WorldModel.fixed_dropout_masks()`, the first call samples
    one mask and every later call reuses it, so a whole rollout behaves like one member of an ensemble
    (epistemic estimate for the policy; context doc 3.8).
    """

    def __init__(self, p: float):
        super().__init__()
        self.p, self.sticky, self.mask = p, False, None

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        if not self.sticky:
            return F.dropout2d(x, self.p, True)
        if self.mask is None or self.mask.shape[:2] != x.shape[:2]:
            keep = torch.rand(x.shape[0], x.shape[1], 1, 1, device=x.device) >= self.p
            self.mask = keep.to(x.dtype) / (1 - self.p)
        return x * self.mask.to(x.dtype)


class ConvGRUCell(nn.Module):
    """r = s(W_r*u + U_r*h); g = s(W_g*u + U_g*h); c = tanh(W*u + U*(r.h)); h' = (1-g).h + g.c   (* = 3x3 conv).

    Dropout2d on the input u and on the output h' (the carried state).
    """

    def __init__(self, ch: int, k: int = 3, dropout: float = 0.1):
        super().__init__()
        self.conv_u = nn.Conv2d(ch, 3 * ch, k, padding=k // 2)                   # W_r, W_g, W (with biases)
        self.conv_h = nn.Conv2d(ch, 2 * ch, k, padding=k // 2, bias=False)       # U_r, U_g
        self.conv_c = nn.Conv2d(ch, ch, k, padding=k // 2, bias=False)           # U
        self.drop_in, self.drop_out = StickyDropout2d(dropout), StickyDropout2d(dropout)

    def forward(self, h, u):
        u = self.drop_in(u)
        ur, ug, uc = self.conv_u(u).chunk(3, 1)
        hr, hg = self.conv_h(h).chunk(2, 1)
        r, g = torch.sigmoid(ur + hr), torch.sigmoid(ug + hg)
        c = torch.tanh(uc + self.conv_c(r * h))
        return self.drop_out((1 - g) * h + g * c)


class SumCell(nn.Module):
    """The gate-free transition (--transition sum): concatenate the state and the input, compute a change, ADD it, and
    normalise:  d = conv3x3(SiLU(conv3x3([h, u])));  h' = GroupNorm(h + d).
    No reset / update gates and no separate candidate: the only memory is the skip h -> h + d. GroupNorm after the
    sum keeps the state's scale fixed over 30 steps (a plain h + d drifts). Hidden width 2C so the parameter count
    (~3.5M at C = 256) matches the ConvGRU's. Dropout2d on the input u and on the output h', as in the ConvGRU, so
    the planner's dropout-mask epistemic term means the same thing.
    """

    def __init__(self, ch: int, k: int = 3, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(2 * ch, 2 * ch, k, padding=k // 2)
        self.conv2 = nn.Conv2d(2 * ch, ch, k, padding=k // 2)
        self.norm = nn.GroupNorm(8, ch)
        self.drop_in, self.drop_out = StickyDropout2d(dropout), StickyDropout2d(dropout)

    def forward(self, h, u):
        u = self.drop_in(u)
        d = self.conv2(F.silu(self.conv1(torch.cat([h, u], 1))))
        return self.drop_out(self.norm(h + d))


class GaussHead(nn.Module):
    """conv3x3 in->hidden, LeakyReLU(0.2), conv3x3 hidden->2*z_ch  ->  (mu, logvar) per cell, each (B, z_ch, 8, 8).

    The last layer runs in fp32 even under bf16 autocast, so the log-variance and the KL are computed in fp32.
    No dropout here: sigma_p is meant to be an aleatoric signal.
    """

    def __init__(self, in_ch: int, hidden: int, z_ch: int, lv_min: float, lv_max: float):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(in_ch, hidden, 3, padding=1), nn.LeakyReLU(0.2))
        self.out = nn.Conv2d(hidden, 2 * z_ch, 3, padding=1)
        self.lv_min, self.lv_max = lv_min, lv_max
        self.mu_res = self.lv_res = None          # optional residual conv heads (WMConfig.prior_mu_res / prior_lv_res)

    def forward(self, x):
        y = self.body(x)
        with torch.autocast(device_type=y.device.type, enabled=False):
            mu, lv = self.out(y.float()).chunk(2, 1)
            if self.mu_res is not None:
                mu = mu + self.mu_res(x.float())
            if self.lv_res is not None:
                lv = lv + self.lv_res(x.float())
        return mu, lv.clamp(self.lv_min, self.lv_max)


def residual_head(in_ch: int, width: int, out_ch: int) -> nn.Sequential:
    """Two 3x3 convs and a 1x1 readout; the readout starts at zero, so adding the head changes nothing until trained."""
    head = nn.Sequential(nn.Conv2d(in_ch, width, 3, padding=1), nn.LeakyReLU(0.2),
                         nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv2d(width, out_ch, 1))
    nn.init.zeros_(head[-1].weight); nn.init.zeros_(head[-1].bias)
    return head


class GlobalGaussHead(nn.Module):
    """PPUU-style head on the flattened hidden map: Linear(in -> hidden), LeakyReLU, Linear(hidden -> hidden),
    LeakyReLU, Linear(hidden -> 2*nz) -> (mu, logvar), each (B, nz). Last layer in fp32, log-variance clamped."""

    def __init__(self, in_feat: int, hidden: int, nz: int, lv_min: float, lv_max: float):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_feat, hidden), nn.LeakyReLU(0.2),
                                  nn.Linear(hidden, hidden), nn.LeakyReLU(0.2))
        self.out = nn.Linear(hidden, 2 * nz)
        self.lv_min, self.lv_max = lv_min, lv_max

    def forward(self, x):
        y = self.body(x.flatten(1))
        with torch.autocast(device_type=y.device.type, enabled=False):
            mu, lv = self.out(y.float()).chunk(2, 1)
        return mu, lv.clamp(self.lv_min, self.lv_max)


class ZExpander(nn.Module):
    """PPUU's z_expander: one Linear(nz -> C*8*8), reshaped to the hidden map (B, C, 8, 8)."""

    def __init__(self, nz: int, C: int):
        super().__init__()
        self.lin, self.C = nn.Linear(nz, C * 64), C

    def forward(self, z):
        return self.lin(z).view(z.shape[0], self.C, 8, 8)


def gauss_kl(mu_q, lv_q, mu_p, lv_p):
    """KL(q || p) for diagonal Gaussians, summed over every latent element (z_ch x 8 x 8) -> (B,). fp32."""
    mu_q, lv_q, mu_p, lv_p = (t.float() for t in (mu_q, lv_q, mu_p, lv_p))
    return 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) / lv_p.exp() - 1).flatten(1).sum(1)


# ---------------------------------------------------------------------------------------------------------------
class WorldModel(nn.Module):
    def __new__(cls, cfg: WMConfig = None, *args, **kw):
        if cfg is not None and getattr(cfg, "arch", "gru") == "dino":       # every script builds WorldModel(cfg)
            from .dino_wm import DinoWM
            return DinoWM(cfg)
        return super().__new__(cls)

    def __init__(self, cfg: WMConfig):
        super().__init__()
        self.cfg = cfg
        C, Z, p = cfg.hidden, cfg.z_ch, cfg.dropout
        self.encoder = build_encoder(cfg.encoder, C)                               # Enc: the only part that differs
        self.P_e = nn.Conv2d(C, C, 1)                                              # encoder -> Pred input (warm-up)
        G = cfg.z_global or cfg.z_seq
        self.P_z = ZExpander(G, C) if G else nn.Conv2d(Z, C, 1)                    # z -> Pred input
        self.A = nn.Sequential(nn.Linear(3, C), nn.LeakyReLU(0.2), nn.Linear(C, C * 64))  # (acc, curv, v) -> 256x8x8
        if cfg.transition not in ("gru", "sum"):
            raise ValueError(f"transition must be 'gru' or 'sum', got {cfg.transition}")
        self.pred = (ConvGRUCell if cfg.transition == "gru" else SumCell)(C, 3, p)   # Pred
        if cfg.z_seq:                                                              # prior fixed N(0, I): no head
            self.prior = nn.Identity()
            self.fut = nn.Conv2d(4 * C, C, 1)                                      # 4 future encodings -> C
            self.posterior = GlobalGaussHead(2 * C * 64, C, G, cfg.logvar_min, cfg.logvar_max)
        elif G:
            self.prior = GlobalGaussHead(C * 64, C, G, cfg.logvar_min, cfg.logvar_max)
            self.posterior = GlobalGaussHead(2 * C * 64, C, G, cfg.logvar_min, cfg.logvar_max)
        else:
            self.prior = GaussHead(C, C, Z, cfg.logvar_min, cfg.logvar_max)
            self.posterior = GaussHead(2 * C, C, Z, cfg.logvar_min, cfg.logvar_max)
            if cfg.prior_mu_res:
                self.prior.mu_res = residual_head(C, cfg.prior_mu_res, Z)
            if cfg.prior_lv_res:
                self.prior.lv_res = residual_head(C, cfg.prior_lv_res, Z)
        self.dec = nn.Sequential(                                                  # Dec: 8 -> 16 -> 32 -> 64, green only
            nn.Conv2d(C, C, 3, padding=1), nn.GroupNorm(8, C), nn.LeakyReLU(0.2), StickyDropout2d(p),
            nn.ConvTranspose2d(C, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.LeakyReLU(0.2), StickyDropout2d(p),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 1, 4, 2, 1))
        self.look_enc = None
        if cfg.post_lookahead:
            if cfg.deterministic or cfg.z_global or cfg.z_seq or cfg.reencode or cfg.residual:
                raise ValueError("post_lookahead: spatial-latent stochastic model without reencode/residual only")
            K = cfg.post_lookahead
            self.look_enc = nn.Sequential(                                          # K x 64 x 64 -> C x 8 x 8
                nn.Conv2d(K, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.LeakyReLU(0.2),
                nn.Conv2d(64, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.LeakyReLU(0.2),
                nn.Conv2d(128, C, 4, 2, 1))
            self.posterior = GaussHead(3 * C, C, Z, cfg.logvar_min, cfg.logvar_max)
        self.dprior = None
        if cfg.diffusion_prior:
            if cfg.deterministic or cfg.z_global or cfg.z_seq or cfg.fixed_prior:
                raise ValueError("diffusion_prior: spatial learned-prior model only")
            from .diffusion_prior import DiffusionPrior, DPConfig
            self.dprior = DiffusionPrior(DPConfig(**cfg.diffusion_prior))
        if cfg.dp_joint and (self.dprior is None or self.dprior.cfg.schedule != "vdm"):
            raise ValueError("dp_joint needs diffusion_prior with schedule 'vdm'")

    # ---- pieces -------------------------------------------------------------------------------------------------
    def encode(self, frames):
        """(B, T, 3, 64, 64) -> (B, T, C, 8, 8); one batched encoder call."""
        B, T = frames.shape[:2]
        return self.encoder(frames.flatten(0, 1)).unflatten(0, (B, T))

    def action_map(self, act, spd):
        """act (B, 2) normalised (acc, curv); spd (B, 1) normalised speed -> (B, C, 8, 8)."""
        return self.A(torch.cat([act, spd], -1)).view(act.shape[0], self.cfg.hidden, 8, 8)

    def zero_z(self, B, device):
        """z = 0 in this model's latent shape: (B, z_global) or (B, z_ch, 8, 8)."""
        G = self.cfg.z_global or self.cfg.z_seq
        return torch.zeros(B, G, device=device) if G else torch.zeros(B, self.cfg.z_ch, 8, 8, device=device)

    def decode(self, h, prev=None):
        """(B, 1, 64, 64). prev: the previous green frame (B, 1, 64, 64), added to the logits if cfg.residual."""
        logits = self.dec(h)
        if self.cfg.residual and prev is not None:
            logits = logits + prev.to(logits.dtype)
        return torch.sigmoid(logits)

    def rollout_step(self, h, z, act, spd, frame=None, prev=None):
        """One imagined step from h (frame i) to h (frame i+1). z (B, z_ch, 8, 8); act (B, 2); spd (B, 1);
        frame: the current frame i (B, 3, 64, 64), read through the encoder if cfg.reencode; prev: the current
        green frame (B, 1, 64, 64) for the residual decoder. Returns (h, green). Used by forward() and the simulator."""
        u = self.P_z(z.to(h.dtype)) + self.action_map(act, spd)
        if self.cfg.reencode:
            if frame is None:
                raise ValueError("reencode model: rollout_step needs the current frame")
            u = u + self.P_e(self.encoder(frame))
        h = self.pred(h, u)
        return h, self.decode(h, prev)

    def prior_params(self, h):
        """(mu_p, logvar_p) of p(z | h): the learned prior head, or N(0, I) if cfg.fixed_prior."""
        if self.cfg.fixed_prior or self.cfg.z_seq:
            z = self.zero_z(h.shape[0], h.device)
            return z, torch.zeros_like(z)
        return self.prior(h)

    def post_params(self, h, e_next, look=None):
        """q(z | h, encoded next frame[, look-ahead summary]). For a post_lookahead model without a summary (code
        that has no ego poses) the summary is zeros."""
        x = torch.cat([h, e_next], 1)
        if self.look_enc is not None:
            x = torch.cat([x, look if look is not None else torch.zeros_like(h)], 1)
        return self.posterior(x)

    def lookahead(self, images, ego_state, n_pred):
        """Look-ahead summaries for steps k = 0 .. n_pred-1 (target frame i+1 = n_cond + k): (B, n_pred, C, 8, 8)."""
        x = self.lookahead_frames(images, ego_state, n_pred, self.cfg.post_lookahead)
        return self.look_enc(x.flatten(0, 1).float()).unflatten(0, x.shape[:2])

    def lookahead_frames(self, images, ego_state, n_pred, K):
        """(B, n_pred, K, 64, 64): for step k (target frame i+1 = n_cond + k), frames i+2 .. i+1+K with their green
        channel warped into frame i+1's pose (world-static road users then sit exactly where they are in frame i+1);
        offsets past the window are zeros."""
        from ..wm_eval import warp_previous
        from ..config import RenderConfig
        n, rc = self.cfg.n_cond, RenderConfig()
        B, L = images.shape[:2]
        pose = ego_state[..., :3]
        stacks = []
        for k in range(n_pred):
            tgt = n + k                                                         # frame i+1
            chans = []
            for d in range(1, K + 1):
                j = tgt + d
                if j >= L:
                    chans.append(images.new_zeros(B, 1, 1, 64, 64))
                    continue
                chans.append(warp_previous(images[:, j, GREEN:GREEN + 1], pose[:, j], pose[:, tgt][:, None], rc)
                             [:, 0].unsqueeze(1).to(images.dtype))
            stacks.append(torch.cat(chans, 1)[:, :, 0])                         # (B, K, 64, 64)
        return torch.stack(stacks, 1)

    def prior_sample(self, h, eps):
        """A prior sample of z given h from GIVEN standard-normal noise eps (same shape as z): mu_p + sigma_p * eps
        for the Gaussian head; with a diffusion prior attached, the DDIM map eps -> z (deterministic given h, eps).
        The single place evaluation code should draw prior latents."""
        if self.dprior is not None:
            return self.dprior.sample(h, eps)
        mu, lv = self.prior_params(h)
        return mu + (0.5 * lv).exp() * eps

    def seq_future_idx(self, n_pred):
        """Indices (into the window) of the real frames the sequence posterior reads: 1/4 .. 4/4 of the horizon."""
        n = self.cfg.n_cond
        return [n - 1 + max(1, round(n_pred * j / 4)) for j in range(1, 5)]

    def seq_posterior(self, h, e, n_pred):
        """q(z | h_{n-1}, future) for z_seq models. h (B, C, 8, 8) after the warm-up; e (B, >= n+n_pred, C, 8, 8)."""
        fut = self.fut(torch.cat([e[:, i] for i in self.seq_future_idx(n_pred)], 1))
        return self.posterior(torch.cat([h, fut], 1))

    def _sample(self, mu, lv, detach=False):
        if detach:
            mu, lv = mu.detach(), lv.detach()
        return mu + (0.5 * lv).exp() * torch.randn_like(mu)

    # ---- warm-up ------------------------------------------------------------------------------------------------
    def warmup(self, e, actions, speeds):
        """e (B, n, C, 8, 8) encoded observed frames; actions (B, >=n-1, 2); speeds (B, >=n, 1).

        Returns h_{n-1} and the list of h_i for the warm-up reconstruction.
        """
        n = e.shape[1]
        h = torch.zeros_like(e[:, 0])
        hs = []
        for i in range(n):
            u = self.P_e(e[:, i])
            if i > 0:
                u = u + self.action_map(actions[:, i - 1], speeds[:, i - 1])
            h = self.pred(h, u)
            hs.append(h)
        return h, hs

    # ---- full pass ----------------------------------------------------------------------------------------------
    def forward(self, images, actions, speeds, n_pred, z_source="mix", z_seq=None, open_loop=None, ego_state=None):
        """images  (B, L, 3, 64, 64) in [0, 1]; for z_source "prior"/"given" only the first n_cond are read
        actions (B, L-1, 2) normalised; speeds (B, L, 1) normalised; act[i] moves frame i -> i+1
        z_source "mix"   training: posterior or (prob p_zdrop) prior, per sample and step
                 "post"  always the posterior (diagnostic: how well z can explain the future)
                 "prior" always the prior (open-loop evaluation, imagination)
                 "given" z_seq[k] (B, z_ch, 8, 8) at rollout step k (e.g. one z shared across dropout masks)
                 "zero"  z = 0 at every step (forced when cfg.deterministic)
        open_loop (B,) bool, "mix" only: which sequences are fully open loop (default: drawn with cfg.p_openloop)
        Returns dict:
            green        (B, n_pred, 1, 64, 64)  predicted frames n_cond .. n_cond+n_pred-1
            green_warm   (B, n_cond, 1, 64, 64)  warm-up reconstructions of frames 0 .. n_cond-1
            kl           (B, n_pred) or None     KL(q || p) per step (fp32), when the posterior is computed
            prior_std    (B, n_pred)             mean prior sigma over the latent, per step
            prior_std_map(B, n_pred, 8, 8)       prior sigma averaged over the z channels, per cell
            z            (n_pred, B, z_ch, 8, 8) the latents used (detached), for reuse via z_source="given"
        """
        n, cfg = self.cfg.n_cond, self.cfg
        if cfg.deterministic:
            z_source = "zero"                       # whatever was asked: a deterministic model has no z
        use_post = z_source in ("mix", "post")
        T_enc = n + n_pred if use_post else n
        e = self.encode(images[:, :T_enc])
        h, hs = self.warmup(e[:, :n], actions, speeds)
        # decoded step by step (not as one B*n batch) so a held dropout mask is per sample: see StickyDropout2d
        real_g = images[:, :n, GREEN:GREEN + 1]
        green_warm = torch.stack([self.decode(hi, real_g[:, j - 1] if j > 0 else None) for j, hi in enumerate(hs)], 1)
        if cfg.reencode and images.shape[1] < n + n_pred - 1:
            raise ValueError(f"reencode model: images must include road/ego frames up to {n + n_pred - 1}")
        prev = real_g[:, n - 1]                     # current green frame: the last real one, then the model's own

        greens, kls, stds, std_maps, zs = [], [], [], [], []
        anchors = []                                # KL(prior || N(0, I)) per step, if cfg.anchor_prior
        lat = []                                    # (posterior logvar, prior logvar, |mu_q - mu_p| / sigma_p) means
        B = h.shape[0]
        if z_source == "mix" and open_loop is None:  # which sequences are fully open loop (drawn once per sequence)
            open_loop = torch.rand(B, device=h.device) < cfg.p_openloop
        z_fixed = None                              # z_seq: one z for the whole rollout
        looks = (self.lookahead(images, ego_state, n_pred)
                 if self.look_enc is not None and use_post and ego_state is not None else None)
        if cfg.z_seq and z_source != "zero":
            mu_p, lv_p = self.prior_params(h)
            if use_post:
                mu_q, lv_q = self.seq_posterior(h, e, n_pred)
                kls.append(gauss_kl(mu_q, lv_q, mu_p, lv_p))
                with torch.no_grad():
                    lat.append(torch.stack([
                        lv_q.float().mean(), lv_p.float().mean(), (mu_q - mu_p).abs().float().mean(),
                        mu_q.float().abs().mean(), mu_p.float().abs().mean(),
                        mu_q.float().std(0).mean() if B > 1 else mu_q.new_zeros((), dtype=torch.float32)]))
                z_q = self._sample(mu_q, lv_q)
            if z_source == "mix":
                z_fixed = torch.where(open_loop.view(B, 1), self._sample(mu_p, lv_p), z_q)
            elif z_source == "post":
                z_fixed = z_q
            elif z_source == "prior":
                z_fixed = self._sample(mu_p, lv_p)
            elif z_source == "given":
                z_fixed = z_seq[0]
            else:
                raise ValueError(z_source)
        for k in range(n_pred):
            i = n - 1 + k                                                          # current frame; predict i+1
            frame = None
            if cfg.reencode:                        # current frame i: real road/ego, the model's own green (k > 0)
                frame = images[:, i] if k == 0 else torch.cat(
                    [images[:, i, :GREEN], prev.to(images.dtype), images[:, i, GREEN + 1:]], 1)
            if z_source == "zero":                  # deterministic: no heads run, z = 0 (P_z(0) = its bias only)
                z = self.zero_z(B, h.device)
                h, g = self.rollout_step(h, z, actions[:, i], speeds[:, i], frame, prev)
                greens.append(g); prev = g
                stds.append(torch.zeros(B, device=h.device)); std_maps.append(torch.zeros(B, 8, 8, device=h.device))
                zs.append(z)
                continue
            if z_fixed is not None:
                h, g = self.rollout_step(h, z_fixed, actions[:, i], speeds[:, i], frame, prev)
                greens.append(g); prev = g
                stds.append(torch.ones(B, device=h.device)); std_maps.append(torch.ones(B, 8, 8, device=h.device))
                zs.append(z_fixed.detach())
                continue
            mu_p, lv_p = self.prior_params(h)
            if use_post:
                mu_q, lv_q = self.post_params(h, e[:, i + 1], looks[:, k] if looks is not None else None)
                if cfg.dp_joint:                    # KL(q || p_diffusion) = CE bound - H(q), per sample, in nats
                    z_q = self._sample(mu_q, lv_q)
                    ent = 0.5 * (math.log(2 * math.pi * math.e) + lv_q.float()).flatten(1).sum(1)
                    kls.append(self.dprior.ce_bound(z_q, h) - ent)
                    if cfg.dp_post_anchor > 0:
                        anchors.append(gauss_kl(mu_q, lv_q, torch.zeros_like(mu_q), torch.zeros_like(lv_q)))
                else:
                    kls.append(gauss_kl(mu_q, lv_q, mu_p, lv_p))
                    if cfg.anchor_prior > 0:
                        anchors.append(gauss_kl(mu_p, lv_p, torch.zeros_like(mu_p), torch.zeros_like(lv_p)))
                with torch.no_grad():
                    lat.append(torch.stack([
                        lv_q.float().mean(), lv_p.float().mean(),
                        ((mu_q - mu_p).abs() / (0.5 * lv_p).exp()).float().mean(),
                        mu_q.float().abs().mean(), mu_p.float().abs().mean(),
                        mu_q.float().std(0).mean() if B > 1 else mu_q.new_zeros((), dtype=torch.float32)]))
                if not cfg.dp_joint:
                    z_q = self._sample(mu_q, lv_q)
            if z_source == "mix":
                if cfg.dp_joint:                    # the diffusion prior's own samples (no gradient, few DDIM steps)
                    z_p = self.dprior.sample(h.detach(), torch.randn_like(mu_p), steps=cfg.dp_train_steps)
                else:
                    z_p = self._sample(mu_p, lv_p, detach=cfg.prior_sg)
                use_prior = ((torch.rand(B, device=h.device) < cfg.p_zdrop) | open_loop)
                use_prior = use_prior.view(B, *([1] * (z_p.dim() - 1)))
                z = torch.where(use_prior, z_p, z_q)
            elif z_source == "post":
                z = z_q
            elif z_source == "prior":
                z = self._sample(mu_p, lv_p) if self.dprior is None else self.prior_sample(h, torch.randn_like(mu_p))
            elif z_source == "given":
                z = z_seq[k]
            else:
                raise ValueError(z_source)
            h, g = self.rollout_step(h, z, actions[:, i], speeds[:, i], frame, prev)
            greens.append(g); prev = g
            sd = (0.5 * lv_p).exp()
            stds.append(sd.flatten(1).mean(1))
            std_maps.append(sd.mean(1) if sd.dim() == 4 else sd.mean(1)[:, None, None].expand(B, 8, 8))
            zs.append(z.detach())
        return {"green": torch.stack(greens, 1), "green_warm": green_warm,
                "kl": torch.stack(kls, 1) if kls else None,
                "kl_anchor": torch.stack(anchors, 1) if anchors else None,
                "prior_std": torch.stack(stds, 1).detach(), "prior_std_map": torch.stack(std_maps, 1).detach(),
                "latent_stats": torch.stack(lat).mean(0) if lat else None,
                "z": torch.stack(zs, 0)}

    def loss(self, batch, n_pred, beta: float | None = None):
        """L = mean_t MSE(rollout) + mean_t MSE(warm-up) + beta * mean_t KL; MSE averaged over pixels.
        `beta` overrides cfg.beta (used by the KL warm-up schedule in train_wm.py)."""
        n = self.cfg.n_cond
        imgs, act, spd = batch["images"], batch["actions"], batch["speed"]
        if self.cfg.best_of > 1 and self.cfg.p_openloop > 0 and not self.cfg.deterministic:
            # open-loop sequences appear best_of times in an expanded batch (independent prior samples); the MSE
            # uses only each sequence's closest copy. Warm-up MSE and KL: averaged over all rows of the batch.
            B, K = imgs.shape[0], self.cfg.best_of
            ol = torch.rand(B, device=imgs.device) < self.cfg.p_openloop
            reps = torch.where(ol, K, 1)
            idx = torch.repeat_interleave(torch.arange(B, device=imgs.device), reps)
            imgs, act, spd = imgs[idx], act[idx], spd[idx]
            out = self(imgs, act, spd, n_pred, z_source="mix", open_loop=ol[idx])
            tgt = imgs[:, n:n + n_pred, GREEN:GREEN + 1]
            se = ((out["green"].float() - tgt) ** 2).mean((2, 3, 4))           # (rows, n_pred)
            with torch.no_grad():                                            # the closest copy of each sequence
                start = torch.cumsum(reps, 0) - reps
                seq = se.mean(1)
                best = torch.stack([start[b] + seq[start[b]:start[b] + reps[b]].argmin() for b in range(B)])
            mse_t = se[best].mean(0)                                          # per rollout step, B rows
        else:
            out = self(imgs, act, spd, n_pred, z_source="mix", ego_state=batch.get("ego_state"))
            tgt = imgs[:, n:n + n_pred, GREEN:GREEN + 1]
            mse_t = ((out["green"].float() - tgt) ** 2).mean((0, 2, 3, 4))       # per rollout step
        mse_warm = ((out["green_warm"].float() - imgs[:, :n, GREEN:GREEN + 1]) ** 2).mean()
        kl = out["kl"].mean() if out["kl"] is not None else torch.zeros((), device=mse_t.device)
        loss = mse_t.mean() + mse_warm + (self.cfg.beta if beta is None else beta) * kl
        anchor = out["kl_anchor"].mean() if out.get("kl_anchor") is not None else torch.zeros((), device=mse_t.device)
        loss = loss + (self.cfg.dp_post_anchor if self.cfg.dp_joint else self.cfg.anchor_prior) * anchor
        ls = out["latent_stats"]
        names = ("post_logvar", "prior_logvar", "mean_gap", "post_mu_abs", "prior_mu_abs", "post_mu_spread")
        lat = {k: (ls[i].item() if ls is not None else 0.0) for i, k in enumerate(names)}
        return loss, {"loss": loss.item(), "mse": mse_t.mean().item(), "mse_warm": mse_warm.item(),
                      "kl": kl.item(), "kl_anchor": anchor.item(), "prior_std": out["prior_std"].mean().item()} | lat

    # ---- pushforward (recover from the model's own drift) ----------------------------------------------------------
    def pushforward_loss(self, batch, k: int, n_pred: int, length: int = 1, beta: float | None = None):
        """Pushforward trick (Brandstetter, Worrall & Welling, ICLR 2022, arXiv 2202.03376), applied through the ELBO.

        1. Without gradient: warm up on the n_cond real frames, then roll k steps on the model's OWN prior samples
           (as in imagination), reaching h at frame i0 = n_cond - 1 + k: a state that has drifted the way prior
           rollouts drift (faded or displaced cars).
        2. With gradient, from that detached state: `length` ordinary ELBO steps. The posterior reads the REAL next
           frame, the decoder is scored against it, and KL(q || p) trains the prior at the drifted state.
        So Pred / Dec / the posterior learn to put back what the rollout lost, and the prior learns what to expect
        from such states. Through the latent rather than plain MSE: after k prior steps the rollout may be on a
        different but plausible branch (a car waiting instead of going); the posterior absorbs which branch really
        happened, so the decoder is not pushed towards the average of the branches (the blur of open-loop MSE).
        No gradient flows through the k-step rollout (the trick's stop-gradient).

        Only for the spatial-latent ConvGRU model without reencode / residual / z_global / z_seq.
        Returns (loss, logs): loss = mean_t MSE + beta * mean_t KL + anchor_prior * mean_t KL(prior || N(0, I))."""
        cfg, n = self.cfg, self.cfg.n_cond
        if cfg.deterministic or cfg.z_seq or cfg.z_global or cfg.reencode or cfg.residual or cfg.dp_joint \
                or cfg.post_lookahead:
            raise ValueError("pushforward_loss: spatial-latent stochastic model without reencode/residual/dp_joint")
        if not 1 <= k <= n_pred - length:
            raise ValueError(f"pushforward_loss: need 1 <= k <= n_pred - length, got k {k}, n_pred {n_pred}, "
                             f"length {length}")
        imgs, act, spd = batch["images"], batch["actions"], batch["speed"]
        with torch.no_grad():
            h, _ = self.warmup(self.encode(imgs[:, :n]), act, spd)
            for j in range(k):
                i = n - 1 + j
                mu_p, lv_p = self.prior_params(h)
                h, _ = self.rollout_step(h, self._sample(mu_p, lv_p), act[:, i], spd[:, i])
        h = h.detach()
        i0 = n - 1 + k
        e = self.encode(imgs[:, i0 + 1:i0 + 1 + length])
        mses, kls, anchors = [], [], []
        for j in range(length):
            i = i0 + j
            mu_p, lv_p = self.prior_params(h)
            mu_q, lv_q = self.posterior(torch.cat([h, e[:, j]], 1))
            kls.append(gauss_kl(mu_q, lv_q, mu_p, lv_p))
            if cfg.anchor_prior > 0:
                anchors.append(gauss_kl(mu_p, lv_p, torch.zeros_like(mu_p), torch.zeros_like(lv_p)))
            h, g = self.rollout_step(h, self._sample(mu_q, lv_q), act[:, i], spd[:, i])
            mses.append(((g.float() - imgs[:, i + 1, GREEN:GREEN + 1].float()) ** 2).mean())
        mse, kl = torch.stack(mses).mean(), torch.stack(kls).mean()
        anchor = torch.stack(anchors).mean() if anchors else torch.zeros((), device=mse.device)
        loss = mse + (cfg.beta if beta is None else beta) * kl + cfg.anchor_prior * anchor
        return loss, {"pf": loss.item(), "pf_mse": mse.item(), "pf_kl": kl.item(), "pf_k": float(k)}

    # ---- stage 2 initialisation ----------------------------------------------------------------------------------
    FRESH = ("prior.", "posterior.", "P_z.", "fut.", "dprior.", "look_enc.")

    def load_warm_start(self, state_dict, pz_init_scale: float = 0.0):
        """Copy a (deterministic) stage-1 model into this one, except the prior, posterior and P_z, which start
        fresh. P_z's bias is copied (stage 1 used z = 0, so P_z(0) = bias) and its weight is set to
        pz_init_scale x PyTorch's default initialisation:
            0     the first forward pass equals stage 1 exactly, BUT the MSE gradient into the posterior is then
                  exactly zero, so the KL alone collapses it onto the prior (seen in run cnn_ws, Nov 3)
            >0    (e.g. 0.01) nearly equal to stage 1, and the posterior gets an MSE gradient from step 1
        Returns the copied keys."""
        own = self.state_dict()
        keep = {k: v for k, v in state_dict.items() if not k.startswith(self.FRESH) and k in own}
        missing = [k for k in own if not k.startswith(self.FRESH) and k not in keep]
        if missing:
            raise KeyError(f"warm start checkpoint lacks {missing[:5]} ... (different encoder or sizes?)")
        self.load_state_dict(keep, strict=False)
        with torch.no_grad():
            C = self.cfg.hidden
            G = self.cfg.z_global or self.cfg.z_seq
            if G:                                   # stage 1 had the spatial P_z; P_z(0) = its bias at every cell
                fresh = nn.Linear(G, C * 64).to(self.P_z.lin.weight.device)
                self.P_z.lin.weight.copy_(fresh.weight * pz_init_scale)
                b = state_dict.get("P_z.bias", state_dict.get("P_z.lin.bias"))
                self.P_z.lin.bias.copy_(b.view(C, 1, 1).expand(C, 8, 8).reshape(-1) if b.numel() == C else b)
            else:
                fresh = nn.Conv2d(self.cfg.z_ch, C, 1).to(self.P_z.weight.device)   # default init
                self.P_z.weight.copy_(fresh.weight * pz_init_scale)
                self.P_z.bias.copy_(state_dict["P_z.bias"])                   # P_z(0) = stage-1's P_z(0)
        return sorted(keep)

    # ---- epistemic helper (for the policy later) ---------------------------------------------------------------
    @contextmanager
    def fixed_dropout_masks(self):
        """Within this block every StickyDropout2d samples one mask on first use and keeps it.
        Typical use: model.train() for dropout, a fixed z_seq, M passes, each inside its own block."""
        mods = [m for m in self.modules() if isinstance(m, StickyDropout2d)]
        for m in mods:
            m.sticky, m.mask = True, None
        try:
            yield
        finally:
            for m in mods:
                m.sticky, m.mask = False, None


def param_counts(model: WorldModel) -> dict:
    count = lambda m: sum(p.numel() for p in m.parameters())
    parts = {k: count(getattr(model, k)) for k in ("encoder", "P_e", "P_z", "A", "embed", "pred", "head", "prior",
                                                    "posterior", "dec", "dprior")
             if getattr(model, k, None) is not None}
    parts["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    parts["total"] = count(model)
    return parts
