"""
launch_kl_ramp_and_traction.py (2026-11-17). EXPLORATORY, NOT A GATE RESULT.
COPY of scripts/dic_2d/train_dic_2d_x43.py (md5 5014528f92447eb6125180e147c74d83) with (x44):
  --trac_random N   E(x, y) traction runs (--tau_trac > 0): the traction points are at N stations at RANDOM x-hat in [0, 1], drawn per
                    coupon and redrawn every call (y stratified across the width as before), instead of the 10 fixed stations x-hat =
                    1/11 .. 10/11 (clfm/problems/random_traction_stations.py). The term is a SUM over stations and width points of
                    (sigma_xx - 1)^2 / (2 T^2), per coupon, batch mean: the tolerance per station is unchanged, so 50 stations weigh 5 times
                    10. 0 = the x33 traction term exactly (no extra random numbers). For E(x) runs the trainer's own --section_random N
                    does the same for the width-average section term (also a sum over stations, same tolerance per station).
  every epoch, when --val_n > 0, the log line and metrics.csv also get (truth-free, decoded fields only):
    weld_depth_val  median over the validation coupons of [mean width-mean E on x-hat 0.05-0.35] - [min width-mean E on 0.30-0.75]
    active_dims     latent dimensions whose code mean varies across the training coupons (variance of mu > 0.01)
    kl_per_coupon   the KL term per coupon (sum over latent dimensions, mean over the training coupons, z = mu encoder outputs)
Without the new options this launcher does exactly what train_dic_2d_x43.py does (the extra log values change no weights).
Text below is the x43 launcher's.
train_dic_2d_x43.py: COPY of scripts/dic_2d/train_dic_2d_x41_gshift.py (md5 b28fa00e3a0762febef1e421fc3c3730) with new options (x43):
  --sshift          NON-SHARED shift decoder (clfm/nn/per_basis_shift_decoder.py): basis k evaluated at (a_k(z) x + g_k(z), y); starts as the plain
                    decoder. Not combinable with --gshift.
  --floor_noise NPZ noise floor on the training data term (clfm/problems/noise_floor.py): max(rec, tau * b), b = what the true field scores
                    in expectation, from the TRAINING-split real no-load traces in NPZ. --floor_tau (default 1).
  --val_n N         (default 0 = off) every epoch: the first N held-out coupons of --samples_dir are encoded from their NOISY data (z = mu,
                    no gradient, nothing trained on them) and their data misfit per term (rec / valid stencils, the trainer's own
                    rec_from_decoded, no floor) is logged as val_rpt_med (median over the N) and val_rpt_mean, printed every epoch, and the
                    checkpoint with the smallest val_rpt_med is kept (checkpoints/stop-epoch=E.ckpt): the truth-free early stop. Held-out
                    coupons beyond the first N are not touched until the scorer.
  --ckpt_every K    (default 0 = off) also keep a checkpoint every K epochs (checkpoints/every-epoch=E.ckpt).
  --micro_batch M   (default 0 = full batch as before) the training batch is split into micro-batches of M coupons and the gradients are
                    accumulated to ONE optimizer step per epoch, each micro-batch's loss weighted by its share of the coupons, so the step
                    is the full-batch step (up to the random collocation draws). Needed for --sshift: its trunk runs once per basis function
                    and a full batch of 61 needs ~90-160 GB. Side effect: the floor (if on) acts per micro-batch, not on the 61-coupon
                    mean. With M > 0, residual() on more than M coupons without gradient (the start / end term reports) is evaluated in
                    chunks of M (values only).
  x43_options.json is written to the run folder (all launcher options, floor level, pool size).
Without the new options this launcher does exactly what train_dic_2d_x41_gshift.py does.
Text below is the x41 launcher's.
  --gshift      shared-shift decoder (clfm/nn/shared_shift_decoder.py).
  --kl_ramp N   linear KL warm-up over N epochs.  --tau_trac T  the x33 uniform-traction loss.  --trac_width N  points across the width.
Everything else (arguments, model, outputs, logging) is the x32 trainer's (train/trainer.py, run unchanged).
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
BASE = Path(__file__).resolve().parent / "trainer.py"

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--kl_ramp", type=int, default=0)
ap.add_argument("--tau_trac", type=float, default=0.0)
ap.add_argument("--trac_width", type=int, default=20)
ap.add_argument("--gshift", action="store_true")
ap.add_argument("--sshift", action="store_true")                                  # (x43)
ap.add_argument("--floor_noise", default=None)                                     # (x43)
ap.add_argument("--floor_tau", type=float, default=1.0)                            # (x43)
ap.add_argument("--val_n", type=int, default=0)                                    # (x43)
ap.add_argument("--ckpt_every", type=int, default=0)                               # (x43)
ap.add_argument("--micro_batch", type=int, default=0)                              # (x43)
ap.add_argument("--trac_random", type=int, default=0)                              # (x44)
mine, rest = ap.parse_known_args()
if mine.gshift and mine.sshift:
    raise SystemExit("STOP: --gshift and --sshift together")

import clfm.nn.fusion_decoder as FM  # noqa: E402

_Base = FM.FusionVAE
RAMP = int(mine.kl_ramp)


class FusionVAEKLRamp(_Base):
    """FusionVAE with kl_ramp_epochs set by --kl_ramp (the x32 build() passes 0)."""

    def __init__(self, *args, **kw):
        kw["kl_ramp_epochs"] = RAMP
        super().__init__(*args, **kw)


FM.FusionVAE = FusionVAEKLRamp
if mine.gshift:                                                  # (x41)
    from clfm.nn.shared_shift_decoder import make_gshift  # noqa: E402
    FM.FusionVAE = make_gshift(FusionVAEKLRamp)
if mine.sshift:                                                  # (x43)
    from clfm.nn.per_basis_shift_decoder import make_sshift  # noqa: E402
    FM.FusionVAE = make_sshift(FusionVAEKLRamp)
import clfm.problems.flat_plate_prior_loss as M  # noqa: E402
if mine.tau_trac > 0:
    from clfm.problems.pointwise_traction_loss import DICPlaneStressLossX33Trac  # noqa: E402
    DICPlaneStressLossX33Trac.TAU_TRAC = float(mine.tau_trac)
    DICPlaneStressLossX33Trac.TRAC_WIDTH = int(mine.trac_width)
    M.DICPlaneStressLossX32Flat = DICPlaneStressLossX33Trac
    if mine.trac_random > 0:                                     # (x44)
        from clfm.problems.random_traction_stations import make_trac_random  # noqa: E402
        M.DICPlaneStressLossX32Flat = make_trac_random(DICPlaneStressLossX33Trac, mine.trac_random)
elif mine.trac_random > 0:
    raise SystemExit("STOP: --trac_random needs --tau_trac > 0 (E(x) runs use the trainer's --section_random)")
FLOOR = None
if mine.floor_noise:                                             # (x43)
    from clfm.problems.noise_floor import make_floored, pool_mean_square  # noqa: E402
    Mc, npool = pool_mean_square(mine.floor_noise)
    M.DICPlaneStressLossX32Flat = make_floored(M.DICPlaneStressLossX32Flat, Mc, mine.floor_tau)
    FLOOR = dict(M=[float(v) for v in Mc], n_pool=npool, tau=mine.floor_tau, npz=mine.floor_noise)
MB = int(mine.micro_batch)
if MB > 0:                                                       # (x43) micro-batches with exact full-batch weighting
    import math  # noqa: E402
    import torch  # noqa: E402
    import torch.utils.data as TUD  # noqa: E402
    _DL = TUD.DataLoader

    def _dataloader(ds, *a, **kw):
        if kw.get("shuffle"):                                    # the trainer's training loader is the only one with shuffle=True
            kw["batch_size"] = MB
        return _DL(ds, *a, **kw)
    TUD.DataLoader = _dataloader
    _VAE = FM.FusionVAE

    class MicroVAE(_VAE):
        def training_step(self, batch, batch_idx):
            out = super().training_step(batch, batch_idx)
            n_all = len(self.trainer.train_dataloader.dataset); n_mb = math.ceil(n_all / MB)
            return out * (batch[0].shape[0] * n_mb / n_all)       # Lightning divides by n_mb: weight = coupons in this micro-batch / all
    MicroVAE.__name__ = _VAE.__name__
    FM.FusionVAE = MicroVAE
    _Loss = M.DICPlaneStressLossX32Flat

    class ChunkedResidual(_Loss):
        def residual(self, vae, z):
            b = z.shape[0]
            if z.requires_grad or b <= MB:
                return super().residual(vae, z)
            tot, agg = 0.0, {}
            for i in range(0, b, MB):
                r, m = super().residual(vae, z[i:i + MB]); w = len(z[i:i + MB]) / b; tot += float(r) * w
                for k, v in m.items():
                    agg[k] = min(agg.get(k, float("inf")), float(v)) if k.endswith("_min") or "E_min" in k else agg.get(k, 0.0) + float(v) * w
            return torch.tensor(tot, device=z.device), agg
    ChunkedResidual.__name__ = _Loss.__name__
    M.DICPlaneStressLossX32Flat = ChunkedResidual
print(f"[x43] sshift={bool(mine.sshift)} gshift={bool(mine.gshift)} floor={'off' if FLOOR is None else 'tau %g, M_c %s from %d training traces' % (mine.floor_tau, ', '.join('%.4g' % v for v in FLOOR['M']), FLOOR['n_pool'])} "
      f"val_n={mine.val_n} ckpt_every={mine.ckpt_every} micro_batch={MB} trac_random={mine.trac_random} kl_ramp={RAMP} tau_trac={mine.tau_trac:g} trac_width={mine.trac_width}"
      + (" (uniform traction at the 10 stations; width-average section term off)" if mine.tau_trac > 0 else " (x32 width-average section term)"), flush=True)

if mine.val_n > 0 or mine.ckpt_every > 0 or MB > 0:             # (x43) extra callbacks / accumulation, added to the trainer's own call
    import math  # noqa: E402
    import torch  # noqa: E402
    import lightning as L  # noqa: E402
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint  # noqa: E402
    from clfm.problems.dic_dataset import DIC2DDataset  # noqa: E402

    def _arg(name, default=None):
        return rest[rest.index(name) + 1] if name in rest else default

    class ValStop(Callback):
        """Truth-free validation: misfit of the first N held-out coupons to their NOISY data, every epoch."""

        def __init__(self, samples, n):
            super().__init__()
            ds = DIC2DDataset(samples, split="holdout")
            if len(ds) <= n:
                raise SystemExit(f"STOP: {len(ds)} held-out coupons, --val_n {n}")
            self.keys = list(ds.keys[:n]); self.u = torch.stack([ds[i][0] for i in range(n)]); self.x = torch.stack([ds[i][1] for i in range(n)])
            tr = DIC2DDataset(samples, split="train"); self.utr = tr.u.clone(); self.nx, self.ny = ds.nx, ds.ny
            xh = torch.linspace(0, 1, self.nx); self.za = (xh >= 0.05) & (xh <= 0.35); self.zw = (xh >= 0.30) & (xh <= 0.75)

        def on_fit_start(self, trainer, pl_module):
            d = Path(trainer.log_dir); d.mkdir(parents=True, exist_ok=True)
            (d / "x43_options.json").write_text(json.dumps(dict(vars(mine), floor=FLOOR, val_keys=self.keys, decoder="sshift" if mine.sshift else ("gshift" if mine.gshift else "plain")), indent=1))

        @torch.no_grad()
        def on_train_epoch_end(self, trainer, pl_module):
            u = self.u.to(pl_module.device); x = self.x.to(pl_module.device)
            mu, _ = pl_module.encode(u); f = pl_module.decode(mu, x); r = []
            for i in range(len(u)):
                rec, m = pl_module.loss.rec_from_decoded(f[i:i + 1], x[i:i + 1], u[i:i + 1]); r.append(m["rec_per_term"])
            r = torch.tensor(r)
            Ew = f[:, :, 2].reshape(len(u), self.nx, self.ny).mean(2).cpu()                       # (x44) decoded width-mean E
            depth = float((Ew[:, self.za].mean(1) - Ew[:, self.zw].min(1).values).median())
            mt, lvt = pl_module.encode(self.utr.to(pl_module.device))
            act = int((mt.var(0) > 0.01).sum()); klc = float((-0.5 * (1 + lvt - mt ** 2 - lvt.exp()).sum(1)).mean())
            pl_module.log("val_rpt_med", float(r.median()), on_epoch=True, on_step=False)
            pl_module.log("val_rpt_mean", float(r.mean()), on_epoch=True, on_step=False)
            pl_module.log("weld_depth_val", depth, on_epoch=True, on_step=False)
            pl_module.log("active_dims", float(act), on_epoch=True, on_step=False)
            pl_module.log("kl_per_coupon", klc, on_epoch=True, on_step=False)
            cm = trainer.callback_metrics
            print(f"[x43 val] epoch {trainer.current_epoch}: val_rpt_med={float(r.median()):.5g} val_rpt_mean={float(r.mean()):.5g} "
                  f"weld_depth_val={depth:.4f} active_dims={act} kl_per_coupon={klc:.4g} "
                  f"train rec_per_term={float(cm['rec_per_term']) if 'rec_per_term' in cm else float('nan'):.5g}"
                  + (f" floor={float(cm['data_floor']):.5g} floored={float(cm['data_floored']):g}" if 'data_floor' in cm else ""), flush=True)

    EXTRA = []
    if MB > 0:
        ACC = math.ceil(len(DIC2DDataset(_arg("--samples_dir"), split="train")) / MB)
        print(f"[x43] micro-batches of {MB} coupons, {ACC} per optimizer step (one step per epoch)", flush=True)
    if mine.val_n > 0:
        EXTRA += [ValStop(_arg("--samples_dir"), mine.val_n),
                  ModelCheckpoint(monitor="val_rpt_med", mode="min", save_top_k=1, filename="stop-{epoch}", save_on_train_epoch_end=True)]
    if mine.ckpt_every > 0:
        EXTRA.append(ModelCheckpoint(every_n_epochs=mine.ckpt_every, save_top_k=-1, filename="every-{epoch}", save_on_train_epoch_end=True))
    _Trainer = L.Trainer

    def _trainer(*a, **kw):
        kw["callbacks"] = list(kw.get("callbacks") or []) + EXTRA
        if MB > 0:
            kw["accumulate_grad_batches"] = ACC
        return _Trainer(*a, **kw)

    L.Trainer = _trainer

sys.argv = [str(BASE)] + rest
runpy.run_path(str(BASE), run_name="__main__")
