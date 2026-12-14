# x32 flat / fusion (2026-11-03): COPY of scripts/dic_2d/train_dic_2d.py. Differences: (1) imports
# DICPlaneStressLossX32Flat (clfm/problems/flat_plate_prior_loss.py) and FusionVAE (clfm/nn/fusion_decoder.py),
# (2) build() uses them; with --fusion_onep the decoder is the toy's Fusion-DeepONet (1 + S) (branch hidden features
# modulate both trunks' hidden layers, running sums), otherwise decode is the parent's; with --tau_flat > 0 the flat
# parent-metal prior of the toy (--flat_soft) is a fifth residual term sum (dE/dx-hat)^2 / (2 tau^2) at --n_flat random
# points per coupon in x-hat in [0, za] U [zb, 1] (--flat_zone, default 0.35 0.64), at the batch's codes and at prior
# draws, with a linear warm-up over --flat_ramp epochs (FlatRamp callback), (3) --fusion_onep requires --trunk_fourier 0,
# (4) new keys flat / flat_mse / flat_prior_mse in the periodic log line and term_report, (5) run-folder suffixes -fu1p,
# -tflat=<tau>, -fz=<za>-<zb> (when not the default zone), (6) after fit, prior_draws.pt: E along x-hat (201 points at
# y = W_hat / 2) for 1000 prior draws z ~ N(0, I) and for the train / holdout codes z = mu, for the population figures.
# Everything else (encoder, branch, trunks, loss terms, optimiser, logging, outputs) is the original; with neither flag
# the run is the original train_dic_2d.py run (same random stream) plus the extra output file.
"""
EXPLORATORY BASELINE, NOT A GATE RESULT.

Train the plane-stress FunctionalVAE (fields ux, uy, E; latent_dim 8) on data/dic_2d_v0 (Sys1,
41 training specimens, full batch) with DICPlaneStressLoss. Step 5 of the 2026-09-30 chat spec;
authorized (gate decisions).

Architecture defaults follow scripts/materials/train_vae.py (p_deeponet 256, h 128, nhl encoder 3 /
branch 2 / trunk 3, grad_clip 0.01, lr 1e-3, num_colloc 100) except latent_dim = 8.

Split enforcement: the training DataLoader is built from DIC2DDataset(split="train") and its IDs are
asserted equal to metadata["train"] and disjoint from metadata["holdout"]. Held-out specimens are
encoded only in `evaluate()` after `trainer.fit` returns; there is no val_dataloader.

Physics terms as tolerances (2026-09-30): each = sum over points of r^2 / (2 tau^2) per
specimen; tau_section = tau_edge = 0.01, gauge weight 1, tau_interior swept {0.03, 0.01, 0.003}.
Each term's value at init and at the end, and its fraction of the total loss, are printed and saved
to terms.json. Per-specimen final rec / n_valid_stencils is saved in eval_*.json (about 0.5 if s_c^2
is right; much higher means s_c^2 is too small, e.g. noise not white in time).

Smoke test:  venv312/bin/python train/trainer.py --fast_dev_run --accelerator cpu
"""
import json
import sys
import argparse
from argparse import ArgumentParser
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
import lightning as L
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint, Callback

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

from clfm.problems.dic_dataset import DIC2DDataset  # noqa: E402
from clfm.problems.plane_stress_loss import DICPlaneStressLoss  # noqa: E402
from clfm.problems.flat_plate_prior_loss import DICPlaneStressLossX32Flat  # noqa: E402  (x32)
from clfm.nn.vae import FunctionalVAE  # noqa: E402
from clfm.nn.fusion_decoder import FusionVAE  # noqa: E402  (x32)
from clfm.nn.fully_connected_nets import FCEncoder, FCTrunk, EnhancedBranchNetwork  # noqa: E402
from clfm.nn.fourier_features import FourierTrunk2D  # noqa: E402
from clfm.nn.split_trunk import SplitTrunk2D, ETrunkX  # noqa: E402

LABEL = "exploratory baseline, not a gate result"


def _block_edges(n, p):
    """Block boundaries for pooling n grid points in blocks of p (last block may be shorter)."""
    return [(s, min(s + p, n)) for s in range(0, n, p)]


def pool_encoder_input(x, m, ph, pw):
    """Mask-aware mean pooling (T3). x: (b, nx, ny, c) filled values; m: (b, nx, ny) bool valid mask.
    Each ph x pw block -> mean of its valid points; a block with no valid point takes the filled value at its
    centre (row r0 + (len-1)//2, col c0 + (len-1)//2). ph = pw = 1 returns x unchanged."""
    if ph == 1 and pw == 1:
        return x
    b, nx, ny, c = x.shape
    rows = _block_edges(nx, ph); cols = _block_edges(ny, pw)
    out = x.new_empty(b, len(rows), len(cols), c)
    mf = m.to(x.dtype)
    for i, (r0, r1) in enumerate(rows):
        for j, (c0, c1) in enumerate(cols):
            w = mf[:, r0:r1, c0:c1]                                      # (b, h, w)
            cnt = w.sum(dim=(1, 2))                                      # (b,)
            s = (x[:, r0:r1, c0:c1] * w[..., None]).sum(dim=(1, 2))      # (b, c)
            centre = x[:, r0 + (r1 - r0 - 1) // 2, c0 + (c1 - c0 - 1) // 2]
            out[:, i, j] = torch.where(cnt[:, None] > 0, s / cnt.clamp(min=1)[:, None], centre)
    return out


class LinearEncoder(nn.Module):
    """T4 F: affine map from the flattened standardized input to [mu, logvar] (no hidden layers)."""

    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.net = nn.Sequential(nn.Linear(input_size, 2 * output_size))

    def forward(self, x):
        return self.net(x.flatten(start_dim=1))


class DisplacementChannelEncoder(nn.Module):
    """Feeds only the (filled) displacement channels 0-1 of u (batch, n, 6) to an FCEncoder.

    T3 options (both off = the original path, bit-identical): pool = (ph, pw) mask-aware block pooling of the
    encoder input; pointwise = per-point standardization. When either is on, the standardization happens here
    (after pooling) and FunctionalVAE.encode is given no u_mean/u_std, so it does not standardize again.
    std_mode: "channel" (one mean/SD per displacement channel, the original statistics) or "pointwise"."""

    def __init__(self, num_sensors, hidden_size, output_size, num_hidden_layers, grid_shape=None, pool=(1, 1),
                 mean=None, std=None, std_raw=None, std_floor=None, noise_k=None, linear=False):
        super().__init__()
        self.linear = bool(linear)
        self.pool = tuple(int(p) for p in pool)
        self.grid_shape = grid_shape
        self.custom = mean is not None
        if self.custom:
            nx, ny = grid_shape
            n_in = len(_block_edges(nx, self.pool[0])) * len(_block_edges(ny, self.pool[1]))
            self.register_buffer("mean_buf", mean.float())
            self.register_buffer("std_buf", std.float())
            if std_raw is not None:
                self.register_buffer("std_raw", std_raw.float())
            self.std_floor = float(std_floor) if std_floor is not None else 0.0
            if noise_k is not None:            # T4 D: per-coupon ghat noise SD = sqrt(s2_xx) * noise_k[c]
                self.register_buffer("noise_k", torch.as_tensor(noise_k, dtype=torch.float32))
        else:
            n_in = num_sensors
        if self.linear:                        # T4 F: mu, logvar = one affine map of the standardized input
            self.inner = LinearEncoder(2 * n_in, output_size)
        else:
            self.inner = FCEncoder(2 * n_in, hidden_size, output_size, num_hidden_layers)
        self.net = self.inner.net          # FunctionalVAE.on_train_epoch_start touches encoder.net[-1]

    def transform(self, u):
        """Encoder input as fed to the MLP when a T3 option is on: pooled, then standardized. (b, n_in, 2)."""
        b = u.shape[0]
        nx, ny = self.grid_shape
        x = u[:, :, :2].reshape(b, nx, ny, 2)
        m = u[:, :, 2].reshape(b, nx, ny) > 0.5
        nk = getattr(self, "noise_k", None)
        if nk is not None and self.training:   # fresh noise each call, training only, before standardization
            sd = u[:, 0, 3].clamp(min=0).sqrt()[:, None] * nk[None, :]          # (b, 2) ghat units
            x = x + torch.randn_like(x) * sd[:, None, None, :]
        x = pool_encoder_input(x, m, *self.pool).reshape(b, -1, 2)
        return (x - self.mean_buf) / self.std_buf

    def forward(self, u):
        if not getattr(self, "custom", False):
            return self.inner(u[:, :, :2])
        return self.inner(self.transform(u))


def encoder_input_stats(train_ds, pool, pointwise):
    """Statistics for the T3 encoder input (computed on the pooled training input).
    pointwise: per-point mean and SD over training coupons, SD floored at 1e-3 of its median (per channel).
    channel: the original per-channel mean/SD (DIC2DDataset.displacement_stats, over valid sensors)."""
    nx, ny = train_ds.nx, train_ds.ny
    u = train_ds.u
    x = u[:, :, :2].reshape(len(u), nx, ny, 2)
    m = u[:, :, 2].reshape(len(u), nx, ny) > 0.5
    xp = pool_encoder_input(x, m, *pool).reshape(len(u), -1, 2)
    if pointwise:
        mean = xp.mean(dim=0)
        std_raw = xp.std(dim=0, unbiased=False)
        floor = 1e-3 * std_raw.median(dim=0).values                      # (2,) per channel
        std = torch.maximum(std_raw, floor[None, :])
        return mean, std, std_raw, float(floor.max())
    cm, cs = train_ds.displacement_stats()
    return cm[:2], cs[:2], None, None


class PeriodicLogger(Callback):
    def __init__(self, log_every=500):
        super().__init__()
        self.log_every = log_every

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch % self.log_every == 0 or trainer.current_epoch == trainer.max_epochs - 1:
            m = trainer.callback_metrics
            keys = ["total_loss", "rec_loss", "kld", "res_loss", "interior", "section", "edge", "gauge",
                    "flat", "flat_mse", "flat_prior_mse", "rec_per_term", "E_min_colloc", "nu_mean_colloc"]   # (x32) flat keys
            print(f"[{LABEL}] epoch {trainer.current_epoch}: " +
                  " ".join(f"{k}={m[k].item():.4g}" for k in keys if k in m), flush=True)


class FlatRamp(Callback):
    """(x32) linear warm-up of the flat prior over `ramp` epochs (the toy's KL-style ramp); factor 1 when ramp <= 0."""

    def __init__(self, loss, ramp):
        super().__init__()
        self.loss, self.ramp = loss, int(ramp)

    def on_train_epoch_start(self, trainer, pl_module):
        self.loss.flat_ramp = min(1.0, trainer.current_epoch / self.ramp) if self.ramp > 0 else 1.0


def build(args, train_ds):
    loss = DICPlaneStressLossX32Flat(                       # (x32) tau_flat = 0 -> the original loss, byte-for-byte
        nx=train_ds.nx, ny=train_ds.ny, W_hat=train_ds.W_hat, nu=args.nu, sigma_applied=1.0,
        num_colloc=args.num_colloc, tau_interior=args.tau_interior, tau_section=args.tau_section,
        tau_edge=args.tau_edge, gauge_weight=args.gauge_weight,
        colloc_margin=getattr(args, "colloc_margin", 0.0),
        section_random=getattr(args, "section_random", 0),
        nu_mode=getattr(args, "nu_mode", "fixed"),
        tau_flat=args.tau_flat, flat_zone=tuple(args.flat_zone), n_flat=args.n_flat,             # (x32)
    )
    if args.fusion_onep and args.trunk_fourier > 0:
        raise ValueError("--fusion_onep requires --trunk_fourier 0 (plain (x, y) trunk, as the toy)")   # (x32)
    pool = tuple(getattr(args, "enc_pool", (1, 1)) or (1, 1))
    pointwise = bool(getattr(args, "enc_pointwise_std", False))
    noise_path = getattr(args, "enc_input_noise", None)
    linear = bool(getattr(args, "enc_linear", False))
    noise_k = None
    if noise_path:
        nz = json.load(open(noise_path))
        sig = torch.tensor(nz["sigma_u_in"], dtype=torch.float64)
        noise_k = (sig / (float(nz["v_c"][0]) ** 0.5 * float(nz["L_ref_median_train_in"]))).float()
    t3 = pool != (1, 1) or pointwise or noise_k is not None
    if t3:
        mean, std, std_raw, floor = encoder_input_stats(train_ds, pool, pointwise)
        encoder = DisplacementChannelEncoder(train_ds.num_sensors, args.h_encoder, args.latent_dim, args.nhl_encoder,
                                             grid_shape=(train_ds.nx, train_ds.ny), pool=pool, mean=mean, std=std,
                                             std_raw=std_raw, std_floor=floor, noise_k=noise_k, linear=linear)
    else:
        encoder = DisplacementChannelEncoder(train_ds.num_sensors, args.h_encoder, args.latent_dim, args.nhl_encoder,
                                             linear=linear)
    branch = EnhancedBranchNetwork(latent_dim=args.latent_dim, hidden_dim=args.h_branch,
                                   output_dim=args.p_deeponet, num_blocks=args.nhl_branch)
    e_x_only = bool(getattr(args, "e_x_only", False))
    k_e = int(getattr(args, "trunk_fourier_E", 0) or 0)
    if k_e > 0 and not e_x_only:
        raise ValueError("--trunk_fourier_E requires --e_x_only (S1)")
    n_u = 2 if e_x_only else 3      # S1: split trunk, u trunk carries ux, uy only
    if args.trunk_fourier > 0:      # cosine half-wave features per axis (as the 1D tz_cos runs)
        trunk = FourierTrunk2D(K=args.trunk_fourier, hidden_size=args.h_trunk, output_size=args.p_deeponet,
                               num_outputs=n_u, num_hidden_layers=args.nhl_trunk)
    else:
        trunk = FCTrunk(input_size=2, hidden_size=args.h_trunk, output_size=args.p_deeponet,
                        num_outputs=n_u, num_hidden_layers=args.nhl_trunk)
    if e_x_only:                    # S1: E trunk on x-hat only (+ cos(pi k x-hat), k = 1..K_E)
        trunk = SplitTrunk2D(trunk, ETrunkX(K=k_e, hidden_size=args.h_trunk, output_size=args.p_deeponet,
                                            num_hidden_layers=args.nhl_trunk))
    if t3:                                  # standardization happens inside the encoder (after pooling)
        u_mean_l = u_std_l = None
    else:
        u_mean, u_std = train_ds.displacement_stats()
        u_mean_l, u_std_l = u_mean.tolist(), u_std.tolist()
    vae = FusionVAE(                                     # (x32) fusion_onep False -> FunctionalVAE.decode
        encoder=encoder, branch=branch, trunk=trunk, num_fields=3, grid=train_ds.grid, lr=args.lr,
        res_weight=1.0, kld_weight=args.kld_weight, loss=loss, det_epochs=0, kl_ramp_epochs=0,
        u_mean=u_mean_l, u_std=u_std_l, lr_schedule=args.lr_schedule, fusion_onep=bool(args.fusion_onep),
    )
    return vae, loss


def term_report(vae, loss, batch, kld_weight, tag):
    """All loss terms on the training batch with z = mu, and each term's fraction of the total."""
    from clfm.utils import kl_divergence
    u, x = batch
    u = u.to(vae.device); x = x.to(vae.device)
    with torch.no_grad():
        mu, logvar = vae.encode(u)
        rec, rm = loss.rec_from_decoded(vae.decode(mu, x), x, u)
        kld = kl_divergence(mu, logvar)
    with torch.enable_grad():
        _, m = loss.residual(vae, mu)
    terms = dict(rec=float(rec), kld_scaled=float(kld_weight * kld), interior=m["interior"],
                 section=m["section"], edge=m["edge"], gauge=m["gauge"])
    if "flat" in m:                                        # (x32)
        terms["flat"] = m["flat"]
    total = sum(terms.values())
    frac = {k: v / total for k, v in terms.items()}
    print(f"[{LABEL}] terms at {tag}: " + " ".join(f"{k}={v:.4g}" for k, v in terms.items()) +
          f" total={total:.4g} | fractions: " + " ".join(f"{k}={v:.3f}" for k, v in frac.items()) +
          f" | rec_per_term={rm['rec_per_term']:.3g} kld={float(kld):.4g} interior_mse={m['interior_mse']:.3g}")
    return dict(terms=terms, total=total, fractions=frac, rec_metrics=rm, residual_metrics=m, kld=float(kld))


@torch.no_grad()
def evaluate(vae, loss, ds, tag):
    """Separate evaluation (after fit): per-specimen metrics with z = mu; decoded fields at sensors."""
    vae.eval()
    out = {"label": LABEL, "split": tag, "per_specimen": {}}
    fields = {}
    for i in range(len(ds)):
        u, x = ds[i]
        u = u[None].to(vae.device); x = x[None].to(vae.device)
        mu, logvar = vae.encode(u)
        f = vae.decode(mu, x)
        rec, rm = loss.rec_from_decoded(f, x, u)
        with torch.enable_grad():
            res, m = loss.residual(vae, mu)
        n_stencils = rm["n_stencils"]
        d = {"rec": float(rec), "residual": float(res), **rm, **m, "n_stencils": n_stencils,
             "rec_over_n_stencils": float(rec) / n_stencils,
             "E_min_sensors": float(f[0, :, 2].min()), "E_neg_frac_sensors": float((f[0, :, 2] < 0).float().mean()),
             "mu": mu[0].tolist(), "sigma": torch.exp(0.5 * logvar[0]).tolist()}
        out["per_specimen"][ds.keys[i]] = d
        fields[ds.keys[i]] = f[0].cpu()
    return out, fields


@torch.no_grad()
def prior_draws(vae, train_ds, hold_ds, n_draw=1000, n_x=201, seed=12345):
    """(x32) E (and ux, uy) along x-hat at y = W_hat / 2 for n_draw prior draws z ~ N(0, I) (fixed seed) and for the
    train / holdout codes z = mu; the population figures are drawn from this file."""
    vae.eval()
    dev = vae.device
    xs = torch.linspace(0.0, 1.0, n_x, device=dev)
    line = torch.stack([xs, torch.full_like(xs, 0.5 * train_ds.W_hat)], dim=1)       # (n_x, 2)
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n_draw, vae.latent_dim, generator=g).to(dev)
    out = {"label": LABEL, "x_line": xs.cpu(), "y_line": 0.5 * train_ds.W_hat, "z_prior": z.cpu()}
    fields = []
    for i in range(0, n_draw, 100):
        zb = z[i:i + 100]
        fields.append(vae.decode(zb, line.unsqueeze(0).expand(len(zb), -1, -1)).cpu())
    out["f_prior"] = torch.cat(fields)                                               # (n_draw, n_x, 3): ux, uy, E
    for tag, ds in (("train", train_ds), ("holdout", hold_ds)):
        u = ds.u.to(dev)
        mu, logvar = vae.encode(u)
        out[f"mu_{tag}"] = mu.cpu(); out[f"sigma_{tag}"] = torch.exp(0.5 * logvar).cpu(); out[f"keys_{tag}"] = list(ds.keys)
        out[f"f_{tag}"] = vae.decode(mu, line.unsqueeze(0).expand(len(mu), -1, -1)).cpu()
    return out


def run_name(args):
    return (f"ld={args.latent_dim}-kld={args.kld_weight}-tauint={args.tau_interior}-nu={args.nu}"
            + (f"-tfc={args.trunk_fourier}" if args.trunk_fourier > 0 else "")
            + (f"-cm={args.colloc_margin}" if getattr(args, "colloc_margin", 0.0) > 0 else "")
            + (f"-ep{args.enc_pool[0]}x{args.enc_pool[1]}" if tuple(getattr(args, "enc_pool", (1, 1))) != (1, 1) else "")
            + ("-eps" if getattr(args, "enc_pointwise_std", False) else "")
            + ("-encnoise" if getattr(args, "enc_input_noise", None) else "")
            + ("-enclin" if getattr(args, "enc_linear", False) else "")
            + (f"-secr={args.section_random}" if getattr(args, "section_random", 0) > 0 else "")
            + ("-ex" if getattr(args, "e_x_only", False) else "")
            + (f"-tfcE={args.trunk_fourier_E}" if getattr(args, "trunk_fourier_E", 0) > 0 else "")
            + (f"-numode={args.nu_mode}" if getattr(args, "nu_mode", "fixed") != "fixed" else "")
            + ("-fu1p" if args.fusion_onep else "")                                                   # (x32)
            + (f"-tflat={args.tau_flat}" if args.tau_flat > 0 else "")                                # (x32)
            + (f"-fz={args.flat_zone[0]}-{args.flat_zone[1]}" if args.tau_flat > 0 and tuple(args.flat_zone) != (0.35, 0.64) else "")
            + f"-ep={args.epochs}-seed={args.seed}" + (f"-{args.run_tag}" if args.run_tag else ""))


def main(args):
    torch.manual_seed(args.seed)
    L.seed_everything(args.seed, workers=True)
    train_ds = DIC2DDataset(args.samples_dir, split="train")
    hold_ds = DIC2DDataset(args.samples_dir, split="holdout")
    meta = train_ds.meta
    assert set(train_ds.keys) == set(meta["train"]) and set(train_ds.keys).isdisjoint(meta["holdout"])
    loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=True, num_workers=0)   # full batch
    loaded_ids = {train_ds.keys[i] for i in range(len(train_ds))}
    assert loaded_ids == set(meta["train"]), "training loader IDs != metadata train IDs"
    print(f"[{LABEL}] train N={len(train_ds)} holdout N={len(hold_ds)} sensors={train_ds.num_sensors} "
          f"grid {train_ds.nx}x{train_ds.ny} W_hat={train_ds.W_hat:.4f} nu={args.nu}")

    vae, loss = build(args, train_ds)
    full_batch = next(iter(DataLoader(train_ds, batch_size=len(train_ds))))
    init_terms = term_report(vae, loss, full_batch, args.kld_weight, "init")

    logger = CSVLogger(save_dir=args.result_dir, name=run_name(args))
    log_dir = Path(logger.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(monitor="total_loss", mode="min", save_top_k=1, save_last=True)
    trainer = L.Trainer(
        accelerator=args.accelerator, devices=1, max_epochs=args.epochs, logger=logger,
        callbacks=[checkpoint, PeriodicLogger(args.log_every), FlatRamp(loss, args.flat_ramp)],   # (x32)
        gradient_clip_val=args.grad_clip if args.grad_clip > 0 else None,
        enable_progress_bar=False, log_every_n_steps=1, fast_dev_run=args.fast_dev_run,
        deterministic=False,
    )
    trainer.fit(vae, loader)            # no val_dataloader: held-out specimens never enter fit

    final = {k: float(v) for k, v in trainer.callback_metrics.items()}
    non_finite = [k for k, v in final.items() if not torch.isfinite(torch.tensor(v))]
    print(f"[{LABEL}] final metrics: " + " ".join(f"{k}={v:.4g}" for k, v in final.items()
                                                  if k in ("total_loss", "rec_loss", "kld", "res_loss", "interior", "section", "edge", "gauge")))
    if non_finite:
        print(f"[{LABEL}] NON-FINITE metrics: {non_finite}")

    loss.flat_ramp = 1.0                                   # (x32) full-weight flat term in the end report and evaluate()
    end_terms = term_report(vae, loss, full_batch, args.kld_weight, "end")
    with open(log_dir / "terms.json", "w") as fh:
        json.dump({"label": LABEL, "init": init_terms, "end": end_terms, "args": vars(args)}, fh, indent=1)

    # separate evaluation, after fit
    ev_tr, f_tr = evaluate(vae, loss, train_ds, "train")
    ev_ho, f_ho = evaluate(vae, loss, hold_ds, "holdout")
    with open(log_dir / "eval_train.json", "w") as fh:
        json.dump(ev_tr, fh)
    with open(log_dir / "eval_holdout.json", "w") as fh:
        json.dump(ev_ho, fh)
    torch.save({"label": LABEL, "train": f_tr, "holdout": f_ho, "x_sensor": train_ds.x,
                "nx": train_ds.nx, "ny": train_ds.ny, "W_hat": train_ds.W_hat}, log_dir / "decoded_fields.pt")
    with open(log_dir / "final_metrics.json", "w") as fh:
        json.dump({"label": LABEL, "final": final, "non_finite": non_finite}, fh, indent=1)
    torch.save(prior_draws(vae, train_ds, hold_ds), log_dir / "prior_draws.pt")      # (x32)
    print(f"[{LABEL}] LOGDIR: {log_dir}")
    return 1 if non_finite else 0


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--samples_dir", default=str(_root / "data" / "dic_2d_v0"))
    p.add_argument("--result_dir", default=str(_root / "results" / "dic_2d_v0"))
    p.add_argument("--run_tag", default="")
    # architecture (materials defaults except latent_dim)
    p.add_argument("--latent_dim", type=int, default=8)
    p.add_argument("--p_deeponet", type=int, default=256)
    p.add_argument("--h_encoder", type=int, default=128)
    p.add_argument("--h_branch", type=int, default=128)
    p.add_argument("--h_trunk", type=int, default=128)
    p.add_argument("--nhl_encoder", type=int, default=3)
    p.add_argument("--nhl_branch", type=int, default=2)
    p.add_argument("--nhl_trunk", type=int, default=3)
    p.add_argument("--grad_clip", type=float, default=0.01)
    p.add_argument("--trunk_fourier", type=int, default=0,
                   help="K > 0: cosine half-wave trunk features cos(pi k x), cos(pi k y), k=1..K (clfm.nn.fourier_features)")
    p.add_argument("--e_x_only", action="store_true",
                   help="S1: split trunk; the E field's trunk takes x-hat only (u_x, u_y trunk unchanged, input (x, y))")
    p.add_argument("--trunk_fourier_E", type=int, default=0,
                   help="S1: K > 0 appends cos(pi k x-hat), k=1..K, to the E trunk's input only; requires --e_x_only")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_schedule", default="constant")
    # loss
    p.add_argument("--nu", type=float, default=0.387)
    p.add_argument("--nu_mode", choices=["fixed", "global", "x"], default="fixed",
                   help="NU3: fixed = --nu (default, bit-identical); global = one learned scalar; x = nu(xhat) from a small "
                        "network of xhat only, shared by all coupons; learned modes start at --nu, bounded to (0.05, 0.49)")
    p.add_argument("--num_colloc", type=int, default=100)
    p.add_argument("--kld_weight", type=float, default=1.0)
    p.add_argument("--tau_interior", type=float, default=0.01)
    p.add_argument("--tau_section", type=float, default=0.01)
    p.add_argument("--tau_edge", type=float, default=0.01)
    p.add_argument("--gauge_weight", type=float, default=1.0)
    p.add_argument("--enc_pool", type=int, nargs=2, default=[1, 1], metavar=("PH", "PW"),
                   help="T3: mask-aware mean pooling of the encoder input over PH x PW grid blocks, before the "
                        "encoder's standardization; 1 1 = off (bit-identical to before)")
    p.add_argument("--enc_pointwise_std", action=argparse.BooleanOptionalAction, default=True,
                   help="T3: per-point standardization of the encoder input (training-set mean field, per-point SD "
                        "floored at 1e-3 of its median). DEFAULT ON since T4 (2026-10-05; T3 B = 'v2 plain'); "
                        "--no-enc_pointwise_std = per-channel standardization as before")
    p.add_argument("--enc_input_noise", default=None, metavar="JSON",
                   help="T4 D: add fresh Gaussian noise to the encoder's displacement-slope input before "
                        "standardization, training only, per-coupon SD from the zero-load noise file "
                        "(results/dic_prep/phase2d_v1/t4/enc_noise.json); off when not given")
    p.add_argument("--enc_linear", action="store_true",
                   help="T4 F: mu and logvar as one affine map of the standardized input (no hidden layers)")
    p.add_argument("--colloc_margin", type=float, default=0.0,
                   help="interior collocation x restricted to [m, 1-m], y unrestricted; 0 = no margin (E1, 2026-10-02)")
    p.add_argument("--section_random", type=int, default=0,
                   help="FX1: N > 0 = width-mean sigma_xx = 1 at N random xhat in [0, 1], resampled each step (same "
                        "tau_section, same per-station normalization); 0 = the 10 fixed stations (bit-identical)")
    # x32: Fusion-DeepONet decoder and flat parent-metal prior (both off = the original script)
    p.add_argument("--fusion_onep", action="store_true",
                   help="x32: Fusion-DeepONet (1 + S) decoder as the toy's --fusion --fusion_onep: branch hidden features "
                        "(input_proj, residual blocks; running sums) modulate the hidden layers of both trunks; needs --trunk_fourier 0")
    p.add_argument("--tau_flat", type=float, default=0.0,
                   help="x32: tolerance of the flat parent-metal prior sum (dE/dx-hat)^2 / (2 tau^2) over --n_flat random points "
                        "per coupon in the parent zones, at the batch's codes and at prior draws; 0 = off (the original loss)")
    p.add_argument("--flat_zone", type=float, nargs=2, default=[0.35, 0.64], metavar=("ZA", "ZB"),
                   help="x32: parent zones x-hat in [0, ZA] and [ZB, 1]; nothing is said about (ZA, ZB)")
    p.add_argument("--n_flat", type=int, default=50, help="x32: random points per coupon and per call for the flat prior")
    p.add_argument("--flat_ramp", type=int, default=2000,
                   help="x32: linear warm-up of the flat prior over this many epochs (the toy's KL-style ramp); 0 = none")
    # run
    p.add_argument("--epochs", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--accelerator", default="cpu")
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--fast_dev_run", action="store_true")
    sys.exit(main(p.parse_args()))
