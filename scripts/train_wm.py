"""Train world model v1. The three team runs differ by flags only (same code, data, seed, steps):

    python scripts/train_wm.py --cache $C --encoder cnn --run cnn
    python scripts/train_wm.py --cache $C --encoder vit --run vit
    python scripts/train_wm.py --cache $C --encoder vit --init_encoder runs/mae/encoder.pt --run vit_mae
    python scripts/train_wm.py --cache $C --encoder cnn --run cnn_nosg --no-prior_sg     # stop-gradient ablation

Two-stage (PPUU-style warm start):
    python scripts/train_wm.py --cache $C --encoder cnn --run cnn_det --deterministic                  # stage 1
    python scripts/train_wm.py --cache $C --encoder cnn --run cnn_ws --init_from runs/cnn_det/best.pt   # stage 2

Action-invariance loss (fix B for lead mirroring; roundabout_wm/invariance.py), off unless --inv_weight > 0:
    python scripts/build_inv_masks.py --cache $C --data_dir $D --out $C/inv_masks                     # once, CPU
    python scripts/train_wm.py --cache $C --encoder cnn --run cnn_inv --init_from runs/cnn_det/best.pt \
        <stage-2 recipe> --inv_weight 0.1 --inv_masks $C/inv_masks
Two extra 2 s rollouts per step (human vs counterfactual acceleration, z = prior mean); logs inv (the penalty),
inv_area (share of pixels in the region) and inv_shift (mean ego displacement between the plans at the end, m).

Pushforward loss (WorldModel.pushforward_loss; Brandstetter et al. 2022, suggested by Yair Schiff), off unless
--pf_weight > 0: per step, roll k steps on the model's own prior samples without gradient, then one ELBO step against
the real next frame; k ~ uniform{1 .. k_now}, k_now growing 1 -> --pf_k_max over --pf_ramp_steps. Logs pf, pf_mse,
pf_kl, pf_k. On HPC with ab_inv4_01's exact recipe: scripts/hpc/pf_train.sbatch.

DINO-WM-style model (roundabout_wm/models/dino_wm.py): frozen pretrained DINOv2 encoder, ViT predictor over the last
4 frames (no GRU), optional per-step latent. Once, on a LOGIN node (compute nodes have no internet):
    pip install 'transformers<5'
    python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/dinov2-small')"
    python scripts/train_wm.py --cache $C --arch dino --deterministic --run dino_det --n_pred 10
    python scripts/train_wm.py --cache $C --arch dino --run dino_z --n_pred 10 --beta 1e-4 --anchor_prior 1e-6 \
        --kl_warmup_steps 2000
(the latent run trains from scratch: one change against dino_det, the latent)

Rerunning the same command resumes from runs/<run>/last.pt (written every --ckpt_minutes), which is what makes
#SBATCH --requeue and the Cloud Bursting idle shutdown survivable.

Validation (val recordings, dropout OFF), all per rollout step, summarised at 1 s / 2 s / 4 s (steps 5/10/20):
    mse_prior    open-loop MSE with z from the learned PRIOR: the number that matters
    mse_post     the same with z from the posterior; gap = prior - post (large and persistent = posterior shortcut)
    empty/copy/warp  baselines: predict nothing; repeat the last observed frame; warp it by the logged ego motion.
                 The gate: beat empty and warp at 1, 2 and 4 s.
    kl_t         KL(q || p) per step
    prior_std_t  mean prior sigma per step (flat or shrinking towards 0 = deterministic prior)
    mass_t       predicted / true green mass per step (falling = cars fading)
    sharp_t      sharpness of one prior sample / sharpness of the truth, sharpness = sum g^2 / sum g (falling = cars
                 smeared or dimmed, even when mass is kept)
    spread_t     mean |difference| between two prior samples of the same window (~0 = z is ignored under the
                 prior, so samples cannot differ: the model is effectively deterministic)
    act_sens     mean |change| of the prediction when the future actions are swapped between samples
                 (speeds re-integrated from the swapped accelerations); ~0 = the model ignores the ego
Every validation also writes samples_<step>.png: true future, 3 prior samples, and the prior sigma map.

Weights & Biases (optional, --wandb): the same train/val numbers as log.csv, the per-step error curves
(model vs baselines over the whole 4 s), and the sample grids. log.csv stays the source of truth. The W&B run id is
kept in runs/<run>/wandb_id.txt, so a requeued job continues the same W&B run. If the compute node has no
internet, run with WANDB_MODE=offline and later `wandb sync runs/<run>/wandb/offline-run-*` from a login node.
"""
import argparse
import contextlib
import csv
import json
import os
import secrets
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows, load_stats
from roundabout_wm.invariance import invariance_loss
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel, param_counts
from roundabout_wm.wm_eval import swap_actions, warp_previous

REPORT_STEPS = (5, 10, 20)
VAL_SEED = 1234                     # fixes which val windows are used; reseeded before every validation          # rollout steps reported in the logs (1 s, 2 s, 4 s at 5 Hz)


def args_():
    cfg = Config()
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--run", required=True, help="run name; outputs in <runs_dir>/<run>")
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--encoder", default="cnn", choices=["cnn", "vit"])
    p.add_argument("--arch", default="gru", choices=["gru", "dino"],
                   help="gru: the ConvGRU model; dino: frozen DINOv2 + ViT predictor over the last --hist frames")
    p.add_argument("--dino", default="dinov2_vits14", help="frozen backbone for --arch dino (torch.hub name)")
    p.add_argument("--hist", type=int, default=4, help="--arch dino: frames the predictor attends over")
    p.add_argument("--pred_depth", type=int, default=6)
    p.add_argument("--pred_width", type=int, default=384)
    p.add_argument("--pred_heads", type=int, default=6)
    p.add_argument("--teacher_forcing", action=argparse.BooleanOptionalAction, default=True,
                   help="--arch dino: train on true history (DINO-WM); --no-teacher_forcing rolls out on predictions")
    p.add_argument("--ss_steps", type=int, default=0,
                   help="--arch dino --no-teacher_forcing: scheduled sampling, P(own prediction) ramps linearly 0 -> 1 "
                        "over this many steps, then stays 1 (0 = off: always own predictions)")
    p.add_argument("--dino_size", type=int, default=112,
                   help="--arch dino: input size; 224 = 16x16 patches of 4 raster px, stacked 2x2 into the 8x8 grid")
    p.add_argument("--dino_ft", type=int, default=0,
                   help="--arch dino: fine-tune DINO's last N blocks (needs --feat_weight 0 --pix_weight > 0); "
                        "encoder lr x0.1 unless --enc_lr_mult is given")
    p.add_argument("--feat_weight", type=float, default=1.0, help="--arch dino: weight of the feature loss")
    p.add_argument("--pix_weight", type=float, default=0.0,
                   help="--arch dino: weight of the pixel loss on predicted frames (0 = decoder trained on true "
                        "features only, as DINO-WM)")
    p.add_argument("--init_encoder", default=None, help="MAE-pretrained encoder weights (vit only)")
    p.add_argument("--deterministic", action="store_true",
                   help="stage 1: no z, no prior/posterior, no KL (the model learns the conditional mean)")
    p.add_argument("--pz_init_scale", type=float, default=0.0,
                   help="stage 2: P_z weight = this x default init (0 = exact stage-1 start, but see load_warm_start)")
    p.add_argument("--best_metric", choices=["auto", "prior", "elbo"], default="auto",
                   help="what best.pt minimises: auto = prior MSE for deterministic runs, validation ELBO for "
                        "stochastic runs (see selection_score)")
    p.add_argument("--anchor_prior", type=float, default=0.0,
                   help="weight of KL(prior || N(0, I)): pins the latent's scale (e.g. 1e-6); 0 = off")
    p.add_argument("--no_decay_pz", action="store_true", help="no weight decay on P_z (see the optimizer comment)")
    p.add_argument("--beta_warmup", type=float, default=0.0,
                   help="KL weight during the warm-up phase (default 0: the KL is free; a small value keeps the "
                        "posterior's means from running away from the prior)")
    p.add_argument("--kl_warmup_steps", type=int, default=0,
                   help="beta = 0 for this many steps, then a linear ramp to --beta over the same number of steps")
    p.add_argument("--init_from", default=None,
                   help="stage 2: warm-start from a stage-1 checkpoint (prior, posterior, P_z start fresh)")
    p.add_argument("--enc_lr_mult", type=float, default=None,
                   help="encoder lr multiplier; default 0.1 with --init_encoder, else 1.0")
    p.add_argument("--n_pred", type=int, default=cfg.data.n_pred)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=1e-6)
    p.add_argument("--p_zdrop", type=float, default=0.5)
    p.add_argument("--z_ch", type=int, default=8)
    p.add_argument("--z_global", type=int, default=0,
                   help="> 0: PPUU-style 1-D z with this many numbers (e.g. 32) instead of the spatial z_ch x 8 x 8")
    p.add_argument("--transition", choices=["gru", "sum"], default="gru",
                   help="Pred: ConvGRU (default) or gate-free sum, h' = GroupNorm(h + f([h, u]))")
    p.add_argument("--residual", action="store_true",
                   help="decoder adds the previous green frame to its logits (PPUU): cars carry over by default")
    p.add_argument("--reencode", action="store_true",
                   help="each rollout step re-reads the current frame (with the model's own green) through the encoder")
    p.add_argument("--p_openloop", type=float, default=0.0,
                   help="share of training sequences that use prior z at every step (tests exposure bias)")
    p.add_argument("--z_seq", type=int, default=0,
                   help="> 0: one latent of this many numbers per sequence (sampled once; fixed N(0, I) prior; "
                        "posterior reads the real frames at 1-4 s); no per-step z")
    p.add_argument("--fixed_prior", action="store_true",
                   help="p(z) = N(0, I) instead of the learned prior head (PPUU fwd-cnn-vae-fp)")
    p.add_argument("--best_of", type=int, default=1,
                   help="> 1 with --p_openloop: K prior rollouts per open-loop sequence, MSE only on the closest "
                        "(variety loss: punishes fading without rewarding blur)")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--dropout_masks", choices=["sequence", "step"], default="sequence",
                   help="sequence: each training sequence draws its dropout masks once and keeps them for all 30 "
                        "steps, the same regime as the epistemic estimate (decided Nov 4); step: a new mask at "
                        "every step (PPUU; used by all runs before Nov 4)")
    p.add_argument("--prior_sg", action=argparse.BooleanOptionalAction, default=True,
                   help="stop-gradient on prior samples in z-dropout training (--no-prior_sg for the ablation)")
    p.add_argument("--inv_weight", type=float, default=0.0,
                   help="action-invariance loss weight (roundabout_wm/invariance.py; 0 = off). Needs --inv_masks")
    p.add_argument("--inv_masks", default=None, help="mask dir from scripts/build_inv_masks.py")
    p.add_argument("--inv_steps", type=int, default=10, help="rollout steps of the invariance loss (10 = 2 s)")
    p.add_argument("--inv_consts", default="-3,-1.5,0,1.5", help="constant counterfactual accelerations, m/s^2")
    p.add_argument("--inv_human_frac", type=float, default=0.5,
                   help="share of counterfactuals that use another window's human acceleration profile")
    p.add_argument("--inv_fwd", type=int, default=8, help="px the region grows along the ego's forward axis")
    p.add_argument("--inv_side", type=int, default=2, help="px the region grows sideways")
    p.add_argument("--inv_near", type=int, default=2, help="px around other road users left out of the region")
    p.add_argument("--inv_target", choices=["rollout", "truth"], default="rollout",
                   help="invariance loss reference: rollout = agree with the human rollout (v1-v3); truth = match the "
                        "TRUE future on the cars that cannot react, z from the human rollout's posterior (v4)")
    p.add_argument("--inv_guard", type=float, default=0.0,
                   help="weight of the mass guard inside the invariance loss (0 = only logged): penalises missing car "
                        "on the true footprints of cars that cannot react, in both rollouts (with gradients)")
    p.add_argument("--inv_z", choices=["sample", "mean"], default="sample",
                   help="latent in the two rollouts: prior samples with shared noise (v2) or the prior mean (v1)")
    p.add_argument("--dp_joint", action="store_true",
                   help="train WITH a diffusion prior (models/diffusion_prior.py, vdm schedule): the ELBO's KL becomes "
                        "the diffusion bound CE(q, p) - H(q); z-dropout steps use diffusion-prior samples. --anchor_prior "
                        "then has no effect (the Gaussian prior head is unused); use --dp_post_anchor")
    p.add_argument("--post_lookahead", type=int, default=0,
                   help="> 0: the posterior also reads the next K frames after the target, ego-motion-free (their road "
                        "users warped into the target frame's pose), so z can carry what others are about to do")
    p.add_argument("--dp_width", type=int, default=128)
    p.add_argument("--dp_blocks", type=int, default=4)
    p.add_argument("--dp_post_anchor", type=float, default=1e-6,
                   help="--dp_joint: weight of KL(q || N(0, I)) (latent-scale anchor in place of --anchor_prior)")
    p.add_argument("--dp_train_steps", type=int, default=8, help="--dp_joint: DDIM steps for z-dropout samples")
    p.add_argument("--dp_sample_steps", type=int, default=25, help="--dp_joint: DDIM steps at evaluation")
    p.add_argument("--dp_clip", type=float, default=20.0, help="--dp_joint: clamp of the predicted z during sampling")
    p.add_argument("--pf_weight", type=float, default=0.0,
                   help="pushforward loss weight (WorldModel.pushforward_loss; 0 = off): k steps on the model's own "
                        "prior samples without gradient, then an ELBO step against the real next frame")
    p.add_argument("--pf_k_max", type=int, default=19, help="pushforward: largest k (prior steps before the ELBO step)")
    p.add_argument("--pf_ramp_steps", type=int, default=10000,
                   help="pushforward curriculum: the largest k allowed grows linearly from 1 to --pf_k_max over this "
                        "many training steps (counted from --pf_start); k is drawn uniformly from 1 .. that")
    p.add_argument("--pf_start", type=int, default=0, help="pushforward: first training step with the loss on")
    p.add_argument("--pf_len", type=int, default=1, help="pushforward: ELBO steps after the k-step drift")
    p.add_argument("--steps", type=int, default=60000, help="set after timing the first run; same for all runs")
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_batches", type=int, default=20)
    p.add_argument("--ckpt_minutes", type=float, default=5.0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_windows", type=int, default=None, help="debug: use only the first N windows per split")
    p.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    p.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "yield-curve"))
    p.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"), help="W&B team/user; shared team = one place")
    a = p.parse_args()
    if a.enc_lr_mult is None:
        a.enc_lr_mult = 0.1 if (a.init_encoder or (a.arch == "dino" and a.dino_ft > 0)) else 1.0
    if a.deterministic and a.init_from:
        p.error("--init_from is for the stochastic stage 2; drop --deterministic")
    if a.inv_weight > 0 and not a.inv_masks:
        p.error("--inv_weight needs --inv_masks (scripts/build_inv_masks.py)")
    if a.inv_weight > 0 and a.reencode:
        p.error("--inv_weight does not support --reencode")
    if a.ss_steps > 0 and (a.arch != "dino" or a.teacher_forcing):
        p.error("--ss_steps needs --arch dino --no-teacher_forcing")
    if a.dp_joint and (a.arch != "gru" or a.deterministic or a.reencode or a.residual or a.z_global or a.z_seq
                       or a.fixed_prior or a.pf_weight > 0):
        p.error("--dp_joint: spatial-latent stochastic gru model only (no reencode/residual/z_global/z_seq/fixed_prior/"
                "pushforward)")
    if a.post_lookahead and (a.arch != "gru" or a.deterministic or a.reencode or a.residual or a.z_global or a.z_seq
                             or a.pf_weight > 0 or a.post_lookahead > a.n_pred - 1):
        p.error("--post_lookahead: spatial-latent stochastic gru model, no pushforward, K <= n_pred - 1")
    if a.pf_weight > 0:
        if a.arch != "gru" or a.deterministic or a.reencode or a.residual or a.z_global or a.z_seq:
            p.error("--pf_weight: spatial-latent stochastic gru model without reencode/residual/z_global/z_seq only")
        if not 1 <= a.pf_k_max <= a.n_pred - a.pf_len:
            p.error(f"--pf_k_max must be in 1 .. n_pred - pf_len = {a.n_pred - a.pf_len}")
    return a


def pf_k(step: int, a, rng) -> int:
    """Pushforward curriculum: k ~ uniform{1 .. k_now}, k_now = 1 + round((pf_k_max - 1) * progress), progress
    rising linearly from 0 at --pf_start to 1 after --pf_ramp_steps more steps."""
    prog = 1.0 if a.pf_ramp_steps <= 0 else min(1.0, max(0, step - a.pf_start) / a.pf_ramp_steps)
    k_now = 1 + int(round((a.pf_k_max - 1) * prog))
    return int(rng.integers(1, k_now + 1))


def loaders(a, cfg):
    split_path = os.path.join(a.cache, "split.json")
    if os.path.exists(split_path):
        split = json.load(open(split_path))
    else:                                    # debugging on a partial cache: train and validate on everything
        recs = sorted(int(d[4:]) for d in os.listdir(a.cache) if d.startswith("rec_"))
        split = {"train": recs, "val": recs}
        print("WARNING: no split.json, validating on training recordings")
    stats_path = os.path.join(a.cache, "stats.json")
    if os.path.exists(stats_path):
        stats = load_stats(stats_path)
    else:
        print("WARNING: no stats.json, inputs are NOT normalised")
        stats = None
    tr = RounDWindows(a.cache, split["train"], cfg, stats, n_pred=a.n_pred,
                      inv_dir=a.inv_masks if a.inv_weight > 0 else None, inv_steps=a.inv_steps)
    va = RounDWindows(a.cache, split["val"], cfg, stats, n_pred=a.n_pred)
    if a.max_windows:
        tr, va = Subset(tr, range(min(a.max_windows, len(tr)))), Subset(va, range(min(a.max_windows, len(va))))
    g = torch.Generator().manual_seed(a.seed)
    kw = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=True, drop_last=True,
              persistent_workers=a.workers > 0)
    # a fixed generator for validation: every validation sees the same windows in the same order
    val_loader = DataLoader(va, shuffle=True, generator=torch.Generator().manual_seed(VAL_SEED), **kw)
    stats = stats or {"speed_mean": 0.0, "speed_std": 1.0, "action_mean": [0.0, 0.0], "action_std": [1.0, 1.0]}
    return DataLoader(tr, shuffle=True, generator=g, **kw), val_loader, len(tr), len(va), stats


def selection_score(v, a, deterministic: bool) -> float:
    """What best.pt minimises on validation.
    deterministic (or --best_metric prior): the open-loop prior MSE, averaged over the horizon.
    stochastic   (--best_metric elbo, the default for stochastic runs): the validation negative ELBO with the run's
                 final beta, i.e. posterior MSE + warm-up MSE + beta * KL. The prior MSE is the wrong criterion for a
                 stochastic model: a single sample is supposed to be worse than the mean, so the lowest prior MSE
                 picks the least stochastic checkpoint (ws_both: step 1,000 of 10,000). The ELBO rewards z that
                 explains the future (low posterior MSE) only as far as the prior can match it (KL), and is not
                 lowered by collapse."""
    metric = a.best_metric if a.best_metric != "auto" else ("prior" if deterministic else "elbo")
    if metric == "prior":
        return v["prior"].mean().item()
    return (v["post"].mean() + v["mse_warm"] + a.beta * v["kl"].mean()).item()


def beta_at(step: int, a) -> float:
    """KL weight at a training step: a.beta_warmup (default 0) for kl_warmup_steps, then a linear ramp to a.beta over
    kl_warmup_steps."""
    w, b0 = a.kl_warmup_steps, getattr(a, "beta_warmup", 0.0)
    if w <= 0 or step >= 2 * w:
        return a.beta
    return b0 if step < w else b0 + (a.beta - b0) * (step - w) / w


def to(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


def per_step(err):
    """(B, T, 1, H, W) squared error -> (T,) mean over batch and pixels."""
    return err.float().mean((0, 2, 3, 4))


@torch.no_grad()
def validate(model, val_loader, a, dev, cfg, stats):
    """All metrics per rollout step, z from the prior unless stated, dropout off."""
    model.eval()
    val_loader.generator.manual_seed(VAL_SEED)       # the SAME val windows every validation (comparable over time)
    n, rc, dt = cfg.data.n_cond, cfg.render, cfg.data.dt
    acc = {k: 0 for k in ("prior", "post", "empty", "copy", "warp", "kl", "std", "mass_pred", "mass_true",
                          "spread", "sq_pred", "sq_true")}
    sens, warm, nb = 0.0, 0.0, 0
    for i, b in enumerate(val_loader):
        if i >= a.val_batches:
            break
        b = to(b, dev)
        imgs, act, spd, st = b["images"], b["actions"], b["speed"], b["ego_state"]
        tgt = imgs[:, n:n + a.n_pred, GREEN:GREEN + 1]

        torch.manual_seed(1234 + i)
        det = model.cfg.deterministic
        out = model(imgs, act, spd, a.n_pred, z_source="prior")
        torch.manual_seed(1234 + i)                                   # same noise, other sample's future actions
        act_sw, spd_sw = swap_actions(act, spd, st, n, stats, dt)
        out_sw = model(imgs, act_sw, spd_sw, a.n_pred, z_source="prior")
        # deterministic: there is no posterior and two samples are identical, so reuse `out` (post/gap/kl/spread = 0)
        look = {"ego_state": b.get("ego_state")} if getattr(model, "look_enc", None) is not None else {}
        post = out if det else model(imgs, act, spd, a.n_pred, z_source="post", **look)
        torch.manual_seed(4321 + i)                                   # a second, independent prior sample
        out2 = out if det else model(imgs, act, spd, a.n_pred, z_source="prior")

        last = imgs[:, n - 1, GREEN:GREEN + 1]
        warp = warp_previous(last, st[:, n - 1, :3], st[:, n:n + a.n_pred, :3], rc)
        acc["prior"] = acc["prior"] + per_step((out["green"] - tgt) ** 2)
        acc["post"] = acc["post"] + per_step((post["green"] - tgt) ** 2)
        acc["empty"] = acc["empty"] + per_step(tgt ** 2)
        acc["copy"] = acc["copy"] + per_step((last[:, None] - tgt) ** 2)
        acc["warp"] = acc["warp"] + per_step((warp - tgt) ** 2)
        acc["kl"] = acc["kl"] + (0 * per_step(tgt) if det else post["kl"].mean(0))
        acc["std"] = acc["std"] + out["prior_std"].mean(0)
        acc["spread"] = acc["spread"] + (out["green"] - out2["green"]).abs().float().mean((0, 2, 3, 4))
        acc["mass_pred"] = acc["mass_pred"] + out["green"].float().sum((2, 3, 4)).mean(0)
        acc["mass_true"] = acc["mass_true"] + tgt.sum((2, 3, 4)).mean(0)
        acc["sq_pred"] = acc["sq_pred"] + (out["green"].float() ** 2).sum((2, 3, 4)).mean(0)
        acc["sq_true"] = acc["sq_true"] + (tgt.float() ** 2).sum((2, 3, 4)).mean(0)
        sens += (out["green"] - out_sw["green"]).abs().float().mean().item()
        warm += ((out["green_warm"].float() - imgs[:, :n, GREEN:GREEN + 1]) ** 2).mean().item()
        nb += 1
    model.train()
    v = {k: (x / nb).cpu() for k, x in acc.items()}
    sharp_pred = v.pop("sq_pred") / v["mass_pred"].clamp_min(1e-8)
    sharp_true = v.pop("sq_true") / v["mass_true"].clamp_min(1e-8)
    v["sharp"] = sharp_pred / sharp_true.clamp_min(1e-8)
    v["mass"] = v.pop("mass_pred") / v.pop("mass_true").clamp_min(1e-8)
    v["gap"] = v["prior"] - v["post"]
    v["act_sens"], v["mse_warm"] = sens / nb, warm / nb
    return v


@torch.no_grad()
def save_samples(model, batch, a, dev, n_cond, path, n_samples=3):
    """One validation window. Rows: true future; prior samples 1..3 (true road/ego + predicted green);
    prior sigma per cell (mean over z channels), drawn as grey = sigma / 1.5 (white = sigma >= 1.5)."""
    model.eval()
    b = {k: v[:1].to(dev) for k, v in batch.items()}
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    truth = imgs[0, n_cond:n_cond + a.n_pred]
    rows = [truth]
    for s in range(n_samples):
        torch.manual_seed(s)
        out = model(imgs, act, spd, a.n_pred, z_source="prior")
        pred = truth.clone()
        pred[:, GREEN:GREEN + 1] = out["green"][0].float()
        rows.append(pred)
    sig = (out["prior_std_map"][0] / 1.5).clamp(0, 1)                         # (T, 8, 8), last sample's prior
    sig = torch.nn.functional.interpolate(sig[:, None], scale_factor=8, mode="nearest").expand(-1, 3, -1, -1)
    rows.append(sig.to(truth.dtype))
    step = max(1, a.n_pred // 10)
    grid = torch.cat([torch.cat(list(r[step - 1::step]), 2) for r in rows], 1)   # columns = steps step, 2*step, ...
    Image.fromarray((grid.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)) \
        .resize((grid.shape[2] * 3, grid.shape[1] * 3), Image.NEAREST).save(path)
    model.train()


def gpu_util():
    """Instantaneous GPU utilisation in % from nvidia-smi (no pynvml needed); "" if unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0]) if out else ""
    except Exception:
        return ""


LOG_FIELDS = (["step", "split", "beta", "loss", "mse", "mse_warm", "feat", "kl", "kl_anchor", "prior_std", "post_logvar", "prior_logvar",
               "mean_gap", "post_mu_abs", "prior_mu_abs", "post_mu_spread", "act_sens", "gap_mean", "s_per_step",
               "gpu_util", "time", "elbo", "inv", "inv_area", "inv_shift", "inv_mass_h", "inv_mass_c", "inv_guard",
               "pf", "pf_mse", "pf_kl", "pf_k"]
              + [f"{m}@{k}" for k in REPORT_STEPS for m in ("prior", "post", "empty", "copy", "warp", "mass", "kl",
                                                             "std", "spread", "sharp")])


class WandB:
    """Thin optional wrapper: every method is a no-op when W&B is off, and a W&B failure never stops training."""

    def __init__(self, a, out_dir, extra_config):
        self.run = None
        if not a.wandb:
            return
        try:
            import wandb
            id_path = os.path.join(out_dir, "wandb_id.txt")
            run_id = open(id_path).read().strip() if os.path.exists(id_path) else secrets.token_hex(6)
            open(id_path, "w").write(run_id)
            self.wandb = wandb
            self.run = wandb.init(project=a.wandb_project, entity=a.wandb_entity, name=a.run, id=run_id,
                                  resume="allow", dir=out_dir, config={**vars(a), **extra_config},
                                  group=a.encoder, job_type="train_wm")
            print(f"W&B: {self.run.url}")
        except Exception as e:                                           # no login, no network, not installed ...
            print(f"WARNING: W&B disabled ({type(e).__name__}: {e}); log.csv is still written")
            self.run = None

    def log(self, d, step):
        if self.run is None:
            return
        try:
            self.run.log({k: v for k, v in d.items() if v != "" and k.split("/")[-1] not in ("step", "split", "time")}, step=step)
        except Exception as e:
            print(f"WARNING: W&B log failed ({e})")

    def curves(self, v, step, n_pred):
        """The whole 1..n_pred error curve of the model against the baselines, as one chart per validation."""
        if self.run is None:
            return
        try:
            xs = [0.2 * k for k in range(1, n_pred + 1)]
            names = ["prior", "post", "empty", "copy", "warp"]
            chart = self.wandb.plot.line_series(xs=xs, ys=[v[k].tolist() for k in names], keys=names,
                                                title=f"val MSE per horizon (step {step})", xname="horizon (s)")
            self.run.log({"val/mse_curve": chart}, step=step)
        except Exception as e:
            print(f"WARNING: W&B curve failed ({e})")

    def image(self, path, step):
        if self.run is None:
            return
        try:
            self.run.log({"val/samples": self.wandb.Image(path, caption="truth / 3 prior samples / prior sigma")},
                         step=step)
        except Exception as e:
            print(f"WARNING: W&B image failed ({e})")

    def finish(self, best):
        if self.run is not None:
            self.run.summary["best_val_mse_prior"] = best
            self.run.finish()


def main():
    a = args_()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    out_dir = os.path.join(a.runs_dir, a.run)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out_dir, "args.json"), "w"), indent=1)

    train_loader, val_loader, n_tr, n_va, stats = loaders(a, cfg)
    print(f"device {dev} | train windows {n_tr} | val windows {n_va} | n_pred {a.n_pred} | "
          f"{'DETERMINISTIC (stage 1)' if a.deterministic else f'prior_sg {a.prior_sg} beta {a.beta}'}")

    wm_cfg = WMConfig(encoder=a.encoder, n_cond=cfg.data.n_cond, z_ch=a.z_ch, dropout=a.dropout,
                      p_zdrop=a.p_zdrop, beta=a.beta, prior_sg=a.prior_sg, deterministic=a.deterministic,
                      p_openloop=a.p_openloop, transition=a.transition, residual=a.residual, reencode=a.reencode,
                      anchor_prior=a.anchor_prior, z_global=a.z_global, best_of=a.best_of,
                      fixed_prior=a.fixed_prior, z_seq=a.z_seq, arch=a.arch, dino=a.dino, hist=a.hist,
                      pred_width=a.pred_width, pred_depth=a.pred_depth, pred_heads=a.pred_heads,
                      teacher_forcing=a.teacher_forcing, pix_weight=a.pix_weight, feat_weight=a.feat_weight,
                      dino_size=a.dino_size, dino_ft=a.dino_ft,
                      diffusion_prior=(dict(z_ch=a.z_ch, h_ch=256, width=a.dp_width, n_blocks=a.dp_blocks,
                                            schedule="vdm", sample_steps=a.dp_sample_steps, clip_x0=a.dp_clip)
                                       if a.dp_joint else None),
                      dp_joint=a.dp_joint, dp_post_anchor=a.dp_post_anchor, dp_train_steps=a.dp_train_steps,
                      post_lookahead=a.post_lookahead)
    if a.arch == "dino":
        from roundabout_wm.models.dino_wm import hidden_size
        wm_cfg.hidden = hidden_size(a.dino, a.hist, a.dino_size)
    model = WorldModel(wm_cfg).to(dev)
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    # --no_decay_pz: no weight decay on P_z. z's scale is free (P_z is linear), so decay shrinking P_z can be undone
    # for free by a larger z: decay then pushes the latent's means and variances up, towards the log-variance cap.
    pz_ids = {id(p) for p in model.P_z.parameters()} if a.no_decay_pz else set()
    groups = [{"params": [p for p in model.parameters() if id(p) not in enc_ids | pz_ids]},
              {"params": enc_params, "lr": a.lr * a.enc_lr_mult}]
    if pz_ids:
        groups.append({"params": list(model.P_z.parameters()), "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.weight_decay)
    pc = param_counts(model)
    print("params (M): " + ", ".join(f"{k} {v / 1e6:.2f}" for k, v in pc.items()))
    json.dump(pc, open(os.path.join(out_dir, "params.json"), "w"), indent=1)
    wb = WandB(a, out_dir, {"params": pc, "n_train_windows": n_tr, "n_val_windows": n_va, "wm_cfg": vars(wm_cfg)})

    step, best = 0, float("inf")
    ckpt = os.path.join(out_dir, "last.pt")
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location=dev)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        step, best = s["step"], s["best"]
        torch.manual_seed(a.seed + step)                              # do not replay the same z/dropout noise
        print(f"resumed from step {step}")
    elif a.init_from:
        src = torch.load(a.init_from, map_location=dev)
        if not src["wm_cfg"].get("deterministic", False):
            print(f"WARNING: {a.init_from} is not a deterministic (stage-1) checkpoint")
        if src["wm_cfg"]["encoder"] != a.encoder:
            raise ValueError(f"--init_from has encoder {src['wm_cfg']['encoder']}, this run {a.encoder}")
        copied = model.load_warm_start(src["model"], pz_init_scale=a.pz_init_scale)
        print(f"warm start from {a.init_from} (step {src['step']}): {len(copied)} tensors copied; "
              f"prior, posterior, P_z fresh (P_z weight = {a.pz_init_scale} x default init)")
    elif a.init_encoder:
        assert a.encoder == "vit", "MAE weights only fit the vit encoder"
        model.encoder.load_state_dict(torch.load(a.init_encoder, map_location=dev))
        print(f"encoder initialised from {a.init_encoder} (encoder lr x{a.enc_lr_mult})")

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                    "wm_cfg": vars(wm_cfg), "stats": stats}, path + ".tmp")
        os.replace(path + ".tmp", path)                              # never leave a half-written checkpoint

    log_path = os.path.join(out_dir, "log.csv")
    new_log = not os.path.exists(log_path)
    fields = LOG_FIELDS
    if not new_log:                                  # resuming: keep the file's own columns (older code may differ)
        with open(log_path) as f:
            fields = next(csv.reader(f), LOG_FIELDS) or LOG_FIELDS
    log_f = open(log_path, "a", newline="")
    log = csv.DictWriter(log_f, fieldnames=fields, extrasaction="ignore")
    if new_log:
        log.writeheader()

    # bf16 autocast only where the GPU has native bf16 (A100/H100/L4: compute capability >= 8). A V100 (7.0) would
    # emulate it slowly or fail, so it trains in fp32.
    use_amp = dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    if dev == "cuda":
        print(f"GPU {torch.cuda.get_device_name()} | {'bf16 autocast' if use_amp else 'fp32 (no native bf16)'}")
    keys = ("loss", "mse", "mse_warm", "kl", "kl_anchor", "prior_std", "post_logvar", "prior_logvar", "mean_gap", "post_mu_abs",
            "prior_mu_abs", "post_mu_spread") + (("feat",) if a.arch == "dino" else ()) + (("inv", "inv_area", "inv_shift", "inv_mass_h", "inv_mass_c", "inv_guard")
                                                  if a.inv_weight > 0 else ()) \
        + (("pf", "pf_mse", "pf_kl", "pf_k") if a.pf_weight > 0 else ())
    inv_consts = tuple(float(x) for x in a.inv_consts.split(","))
    pf_rng = np.random.default_rng(a.seed + 7 * step)               # k draws; reseeded on resume like torch
    last_ckpt, t0 = time.time(), time.time()
    run = {k: 0.0 for k in keys}; run_n = 0
    model.train()
    while step < a.steps:
        for b in train_loader:
            if a.ss_steps > 0:                       # scheduled sampling: P(own prediction) 0 -> 1
                model.ss_p = min(1.0, step / a.ss_steps)
            b = to(b, dev)
            masks = model.fixed_dropout_masks() if a.dropout_masks == "sequence" else contextlib.nullcontext()
            with masks, torch.autocast(dev, dtype=torch.bfloat16, enabled=use_amp):
                loss, logs = model.loss(b, a.n_pred, beta=beta_at(step, a))
                if a.inv_weight > 0:                 # same dropout masks as the main loss (same block)
                    inv, inv_logs = invariance_loss(model, b, stats, cfg.render, cfg.data.dt, H=a.inv_steps,
                                                    consts=inv_consts, human_frac=a.inv_human_frac,
                                                    fwd=a.inv_fwd, side=a.inv_side, near=a.inv_near, z_mode=a.inv_z,
                                                    guard=a.inv_guard, target=a.inv_target)
                    loss = loss + a.inv_weight * inv
                    logs = logs | inv_logs | {"loss": loss.item()}
                if a.pf_weight > 0 and step >= a.pf_start:  # same dropout masks: the drift is this sequence's own
                    pf, pf_logs = model.pushforward_loss(b, pf_k(step, a, pf_rng), a.n_pred, length=a.pf_len,
                                                         beta=beta_at(step, a))
                    loss = loss + a.pf_weight * pf
                    logs = logs | pf_logs | {"loss": loss.item()}
                elif a.pf_weight > 0:
                    logs = logs | {"pf": 0.0, "pf_mse": 0.0, "pf_kl": 0.0, "pf_k": 0.0}
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}: {logs}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            for k in keys:
                run[k] += logs[k]
            run_n += 1

            if step % 100 == 0:
                m = {k: run[k] / run_n for k in keys}
                sps = (time.time() - t0) / run_n
                gu = gpu_util()
                print(f"step {step} | beta {beta_at(step, a):.1e} | loss {m['loss']:.5f} mse {m['mse']:.5f} warm {m['mse_warm']:.5f} "
                      f"kl {m['kl']:.1f} prior_std {m['prior_std']:.3f} | logvar post {m['post_logvar']:.2f} "
                      f"prior {m['prior_logvar']:.2f} | {sps:.3f} s/step gpu {gu}%"
                      + (f" | feat {m['feat']:.4f}" if a.arch == "dino" else "")
                      + (f" | inv {m['inv']:.5f} area {m['inv_area']:.3f} shift {m['inv_shift']:.1f} m"
                         f" mass {m['inv_mass_h']:.2f}/{m['inv_mass_c']:.2f} guard {m['inv_guard']:.4f}"
                         if a.inv_weight > 0 else ""))
                log.writerow({"step": step, "split": "train", "beta": beta_at(step, a), **m, "s_per_step": sps, "gpu_util": gu,
                              "time": time.time()})
                log_f.flush()
                wb.log({f"train/{k}": x for k, x in m.items()} | {"train/s_per_step": sps, "train/gpu_util": gu},
                       step)
                run = {k: 0.0 for k in keys}; run_n = 0; t0 = time.time()

            if step % a.val_every == 0 or step >= a.steps:
                v = validate(model, val_loader, a, dev, cfg, stats)
                row = {"step": step, "split": "val", "mse": v["prior"].mean().item(), "mse_warm": v["mse_warm"],
                       "kl": v["kl"].mean().item(), "prior_std": v["std"].mean().item(),
                       "act_sens": v["act_sens"], "gap_mean": v["gap"].mean().item(), "time": time.time(),
                       "elbo": (v["post"].mean() + v["mse_warm"] + a.beta * v["kl"].mean()).item()}
                print(f"  VAL (step {step})        " + "  ".join(f"{k * 0.2:.0f}s" .rjust(9) for k in REPORT_STEPS))
                for name in ("prior", "post", "empty", "copy", "warp", "mass", "sharp", "spread", "kl", "std"):
                    vals = [v[name][min(k, len(v[name])) - 1].item() for k in REPORT_STEPS]
                    for k, x in zip(REPORT_STEPS, vals):
                        row[f"{name}@{k}"] = x
                    fmt = "{:9.1f}" if name == "kl" else "{:9.3f}" if name in ("mass", "std", "sharp") else "{:9.5f}"
                    print(f"    {name:6s}               " + "  ".join(fmt.format(x) for x in vals))
                print(f"    act_sens {v['act_sens']:.5f} | warm-up mse {v['mse_warm']:.5f} | "
                      f"gap(prior-post) mean {v['gap'].mean().item():.5f}")
                log.writerow(row)
                log_f.flush()
                sample_path = os.path.join(out_dir, f"samples_{step:06d}.png")
                val_loader.generator.manual_seed(VAL_SEED)      # same sample scene every validation
                save_samples(model, next(iter(val_loader)), a, dev, cfg.data.n_cond, sample_path)
                wb.log({f"val/{k}": x for k, x in row.items()}, step)
                wb.curves(v, step, a.n_pred)
                wb.image(sample_path, step)
                score = selection_score(v, a, wm_cfg.deterministic)
                if score < best:
                    best = score
                    save(os.path.join(out_dir, "best.pt"))

            if time.time() - last_ckpt > a.ckpt_minutes * 60:
                save(ckpt); last_ckpt = time.time()
            if step >= a.steps:
                break
    save(ckpt)
    wb.finish(best)
    print(f"done at step {step}, best validation score ({'prior MSE' if wm_cfg.deterministic or a.best_metric == 'prior' else a.best_metric if a.best_metric != 'auto' else 'ELBO'}) {best:.5f}")


if __name__ == "__main__":
    main()
