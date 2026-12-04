"""A diffusion prior p(z | h) over the world model's spatial latent, to replace the diagonal Gaussian prior head.

Why. The Gaussian prior gives every one of the z_ch x 8 x 8 latent numbers its own mean and width, independently. It
cannot say "this road user either stays HERE or is THERE" (two modes, correlated over neighbouring cells): it can only
widen or ignore the choice. Measured on v4: prior samples are 3-5x under-dispersed, wrong together, and a
single-latent flip only nudges positions; go / wait is decided by h. A denoising diffusion model conditioned on h
can represent multimodal, spatially correlated distributions (cf. LSGM, Vahdat, Kreis & Kautz, NeurIPS 2021, where
the VAE's prior is a score model in latent space).

Here the world model stays FROZEN and only the prior is learned, from the posterior's latents (scripts/train_dprior.py):
pairs (h, z ~ q(z | h, next real frame)) collected along rollouts that mix posterior and Gaussian-prior steps as v4 was
trained. So p(z | h) is fitted to the same target the Gaussian prior head was fitted to by the KL, with a richer family.

Model: epsilon prediction (DDPM, Ho et al. 2020), cosine noise schedule (Nichol & Dhariwal 2021), a small conv net on
the 8 x 8 grid: input = z_t projected + h projected, timestep embedding added in every residual block (FiLM).
Sampling: DDIM with eta = 0 (Song et al. 2021), which is a DETERMINISTIC map from the initial noise eps (same shape
as z) to z. So "same noise, different dropout mask" (the planner's epistemic term) and "resample only step k's
noise" (yield_starts --flip) keep their meaning: prior_sample(h, eps) for the Gaussian is mu + sigma * eps, for the
diffusion prior it is DDIM(h, x_T = eps).

Latents are standardised per channel with the posterior samples' mean / std (buffers set once by set_norm).

Two schedules:
    "cosine"  discrete t = 1..T, alpha_bar from Nichol & Dhariwal's cosine; the frozen prior (train_dprior.py)
    "vdm"     continuous u in [0, 1], linear log-SNR gamma(u) = gamma_min + (gamma_max - gamma_min) u,
              alpha^2 = sigmoid(-gamma), sigma^2 = sigmoid(gamma) (Kingma et al., Variational Diffusion Models,
              2021). Used for JOINT training with the world model (WMConfig.dp_joint), because it gives a bound in
              nats with a constant weight:
                  CE(q, p) = E_q[-log p(z | h)] <= 1/2 (gamma_max - gamma_min) E_u,eps ||eps - eps_hat(z_u, u, h)||^2
                                                   + KL(q(z_1 | z) || N(0, I)) + reconstruction constant
              and KL(q || p) = CE(q, p) - H(q) replaces the Gaussian KL in the ELBO (LSGM's formulation).
              No standardisation (z_mean 0, z_std 1): the latent's scale is the model's own.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DPConfig:
    z_ch: int = 8
    h_ch: int = 256
    width: int = 128
    n_blocks: int = 4
    T: int = 1000                  # training timesteps
    sample_steps: int = 25         # DDIM steps at sampling time
    clip_x0: float = 6.0           # clamp of the predicted standardised x0 during sampling (|z| in std units)
    schedule: str = "cosine"       # "cosine" (discrete, frozen prior) or "vdm" (continuous, joint training)
    gamma_min: float = -13.3       # vdm: log-SNR range (Kingma et al. 2021 defaults)
    gamma_max: float = 5.0

    def to_dict(self):
        return asdict(self)


def cosine_alpha_bar(T: int, s: float = 0.008) -> torch.Tensor:
    """alpha_bar(t) for t = 0 .. T (T + 1 values), Nichol & Dhariwal's cosine schedule, alpha_bar(0) = 1."""
    t = torch.linspace(0, T, T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = (f / f[0]).clamp(min=1e-5, max=1.0)
    return ab.float()


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, c), c)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of integer timesteps t (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, c: int, emb: int):
        super().__init__()
        self.n1, self.c1 = _gn(c), nn.Conv2d(c, c, 3, padding=1)
        self.film = nn.Linear(emb, 2 * c)
        self.n2, self.c2 = _gn(c), nn.Conv2d(c, c, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        y = self.c1(F.silu(self.n1(x)))
        scale, shift = self.film(e)[:, :, None, None].chunk(2, 1)
        y = self.n2(y) * (1 + scale) + shift
        return x + self.c2(F.silu(y))


class DiffusionPrior(nn.Module):
    """epsilon_theta(z_t, t, h). All arithmetic in fp32."""

    def __init__(self, cfg: DPConfig | None = None, **kw):
        super().__init__()
        self.cfg = cfg = cfg or DPConfig(**kw)
        W, E = cfg.width, cfg.width * 2
        self.inp = nn.Conv2d(cfg.z_ch, W, 3, padding=1)
        self.hproj = nn.Sequential(_gn(cfg.h_ch), nn.Conv2d(cfg.h_ch, W, 1))
        self.temb = nn.Sequential(nn.Linear(W, E), nn.SiLU(), nn.Linear(E, E))
        self.blocks = nn.ModuleList(ResBlock(W, E) for _ in range(cfg.n_blocks))
        self.out = nn.Sequential(_gn(W), nn.SiLU(), nn.Conv2d(W, cfg.z_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        if cfg.schedule not in ("cosine", "vdm"):
            raise ValueError(f"schedule must be 'cosine' or 'vdm', got {cfg.schedule}")
        self.register_buffer("alpha_bar", cosine_alpha_bar(cfg.T), persistent=False)
        self.register_buffer("z_mean", torch.zeros(cfg.z_ch))
        self.register_buffer("z_std", torch.ones(cfg.z_ch))

    # ---- normalisation ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def set_norm(self, z: torch.Tensor):
        """z (N, z_ch, 8, 8) posterior samples -> per-channel mean / std buffers."""
        z = z.float().transpose(0, 1).flatten(1)
        self.z_mean.copy_(z.mean(1))
        self.z_std.copy_(z.std(1).clamp(min=1e-4))

    def _norm(self, z):
        return (z.float() - self.z_mean[None, :, None, None]) / self.z_std[None, :, None, None]

    def _denorm(self, x):
        return x * self.z_std[None, :, None, None] + self.z_mean[None, :, None, None]

    # ---- network ----------------------------------------------------------------------------------------------------
    def eps_hat(self, x_t, t, h):
        """x_t (B, z_ch, 8, 8) standardised noisy latent, t (B,) ints in 1..T, h (B, h_ch, 8, 8) -> predicted noise."""
        e = self.temb(timestep_embedding(t, self.cfg.width))
        x = self.inp(x_t.float()) + self.hproj(h.float())
        for b in self.blocks:
            x = b(x, e)
        return self.out(x)

    # ---- vdm schedule -------------------------------------------------------------------------------------------------
    def gamma(self, u):
        return self.cfg.gamma_min + (self.cfg.gamma_max - self.cfg.gamma_min) * u

    def ab_vdm(self, u):
        """alpha^2 = sigmoid(-gamma(u))."""
        return torch.sigmoid(-self.gamma(u))

    def ce_bound(self, z, h):
        """Upper bound on -log p(z | h), in nats, per sample (B,), summed over all latent elements (vdm schedule).
        One u ~ U(0, 1) per sample. Differentiable in z (posterior), h and the network."""
        c = self.cfg
        if c.schedule != "vdm":
            raise ValueError("ce_bound needs schedule='vdm'")
        with torch.autocast(device_type=z.device.type, enabled=False):
            x = z.float()
            B, D = x.shape[0], x[0].numel()
            u = torch.rand(B, device=x.device)
            g = self.gamma(u)[:, None, None, None]
            a, sg = torch.sigmoid(-g).sqrt(), torch.sigmoid(g).sqrt()
            eps = torch.randn_like(x)
            e_hat = self.eps_hat(a * x + sg * eps, u * c.T, h.float())
            diff = 0.5 * (c.gamma_max - c.gamma_min) * ((eps - e_hat) ** 2).flatten(1).sum(1)
            a1 = torch.sigmoid(torch.tensor(-c.gamma_max, device=x.device))           # alpha_1^2
            s1 = 1 - a1                                                                # sigma_1^2
            prior = 0.5 * (s1 + a1 * x ** 2 - 1 - s1.log()).flatten(1).sum(1)
            recon = D * (0.5 * (math.log(2 * math.pi) + c.gamma_min) + 0.5)            # E[-log N(z; z_0/a_0, ...)]
            return diff + prior + recon

    # ---- training ---------------------------------------------------------------------------------------------------
    def loss(self, z0, h, t=None):
        """Denoising loss E_t,eps || eps - eps_hat(sqrt(ab) x0 + sqrt(1 - ab) eps, t, h) ||^2 (mean over elements).
        z0 posterior samples (B, z_ch, 8, 8); h the world model's state they were drawn at (detached).
        Cosine schedule only (the frozen prior); joint training uses ce_bound."""
        if self.cfg.schedule != "cosine":
            raise ValueError("loss() is the cosine-schedule objective; use ce_bound for vdm")
        x0 = self._norm(z0)
        B = x0.shape[0]
        if t is None:
            t = torch.randint(1, self.cfg.T + 1, (B,), device=x0.device)
        ab = self.alpha_bar[t][:, None, None, None]
        eps = torch.randn_like(x0)
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return F.mse_loss(self.eps_hat(x_t, t, h.detach()), eps)

    # ---- sampling ---------------------------------------------------------------------------------------------------
    def timesteps(self, steps: int | None = None):
        """DDIM timesteps T = t_S > ... > t_1 >= 1 (evenly spaced)."""
        S = steps or self.cfg.sample_steps
        return torch.linspace(self.cfg.T, 1, S).round().long().unique_consecutive()

    def _grid(self, steps):
        """[(alpha_bar, embedding time)] from the noisiest to the cleanest sampling step, and the final alpha_bar."""
        if self.cfg.schedule == "cosine":
            ts = self.timesteps(steps).tolist()
            return [(self.alpha_bar[t], float(t)) for t in ts], self.alpha_bar.new_tensor(1.0)
        S = steps or self.cfg.sample_steps
        us = torch.linspace(1.0, 0.0, S + 1, device=self.alpha_bar.device)
        return [(self.ab_vdm(u), float(u) * self.cfg.T) for u in us[:-1]], self.ab_vdm(us[-1])

    @torch.no_grad()
    def sample(self, h, eps, steps: int | None = None):
        """DDIM, eta = 0: x_T = eps (B, z_ch, 8, 8) standard normal -> z. Deterministic given (h, eps)."""
        with torch.autocast(device_type=eps.device.type, enabled=False):
            x = eps.float()
            grid, ab_end = self._grid(steps)
            for j, (ab, t) in enumerate(grid):
                tt = torch.full((x.shape[0],), t, device=x.device)
                e = self.eps_hat(x, tt, h.float())
                x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-self.cfg.clip_x0, self.cfg.clip_x0)
                ab_next = grid[j + 1][0] if j + 1 < len(grid) else ab_end
                e = (x - ab.sqrt() * x0) / (1 - ab).sqrt()             # noise consistent with the clamped x0
                x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * e
            return self._denorm(x).to(h.dtype)
