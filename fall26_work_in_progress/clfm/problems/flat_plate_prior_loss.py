"""
DICPlaneStressLoss + flat parent-metal prior on E (x32, 2026-11-03).

The soft flat prior of the toy (october_30_x30/noise_sweep1d_x31y.py, --flat_soft) written as a fifth residual term in
the units of the other physics terms (sum over points of r^2 / (2 tau^2) per specimen, batch mean):

    flat = sum_{k=1..n_flat} (dE/dx-hat)^2 (x_k, y_k) / (2 tau_flat^2),   x_k uniform in [0, za] U [zb, 1], y_k uniform in [0, W_hat],

evaluated at the batch's codes z AND at the same number of prior draws z ~ N(0, I) (the toy's flat + flat_prior), so the
prior holds for generated coupons as well as for reconstructions. It says nothing about the levels of the two parent
metals and nothing inside (za, zb) (the weld and its transitions); only that E does not vary along x-hat in the two
parent zones. A linear warm-up factor (set by the trainer, see FlatRamp in train/trainer.py)
multiplies the term as the toy's KL-style ramp did. tau_flat = 0 (default) is byte-for-byte DICPlaneStressLoss:
no extra random numbers are drawn and residual() returns the parent's total and metrics.
"""
from typing import Dict, Tuple

import torch
from torch import Tensor

from clfm.utils import grad
from clfm.problems.plane_stress_loss import DICPlaneStressLoss

__all__ = ["DICPlaneStressLossX32Flat"]


class DICPlaneStressLossX32Flat(DICPlaneStressLoss):
    def __init__(self, *args, tau_flat: float = 0.0, flat_zone=(0.35, 0.64), n_flat: int = 50, **kwargs):
        super().__init__(*args, **kwargs)
        za, zb = (float(v) for v in flat_zone)
        if not (0.0 <= za < zb <= 1.0):
            raise ValueError(f"flat_zone={flat_zone}: need 0 <= za < zb <= 1 (parent zones are [0, za] and [zb, 1])")
        if tau_flat < 0 or int(n_flat) <= 0:
            raise ValueError("tau_flat must be >= 0 and n_flat > 0")
        self.tau_flat = float(tau_flat)
        self.flat_zone = (za, zb)
        self.n_flat = int(n_flat)
        self.flat_ramp = 1.0          # warm-up factor, set each epoch by the trainer's FlatRamp callback

    # ------------------------------------------------------------------ flat prior
    def flat_points(self, b: int) -> Tensor:
        """(b, n_flat, 2): x-hat uniform over [0, za] U [zb, 1] (density proportional to length), y uniform in [0, W_hat]."""
        dev, dt = self.sensor_xy.device, self.sensor_xy.dtype
        za, zb = self.flat_zone
        L1, L2 = za, 1.0 - zb
        r = torch.rand(b, self.n_flat, 1, device=dev, dtype=dt) * (L1 + L2)
        xf = torch.where(r < L1, r, zb + (r - L1))
        yf = torch.rand(b, self.n_flat, 1, device=dev, dtype=dt) * self.W_hat
        return torch.cat([xf, yf], dim=2)

    def flat_term(self, vae, z: Tensor) -> Tuple[Tensor, Tensor]:
        """(term, sum of squares per specimen) for codes z: sum_k (dE/dx-hat)^2 / (2 tau_flat^2), batch mean."""
        pts, _, _, e = self._decode_grad(vae, z, self.flat_points(z.shape[0]))
        e_x = grad(e, pts)[:, :, 0:1]
        sq = (e_x ** 2).sum(dim=(1, 2))                                           # (b,)
        return (sq / (2.0 * self.tau_flat ** 2)).mean(), sq

    # ------------------------------------------------------------------ residual
    def residual(self, vae, z: Tensor) -> Tuple[Tensor, Dict]:
        total, metrics = super().residual(vae, z)
        if self.tau_flat <= 0.0:
            return total, metrics
        flat_post, sq_post = self.flat_term(vae, z)
        flat_prior, sq_prior = self.flat_term(vae, torch.randn_like(z))
        flat = self.flat_ramp * (flat_post + flat_prior)
        total = total + flat
        metrics.update({
            "residual": total.item(),
            "flat": flat.item(),                                     # what enters the loss (ramped)
            "flat_post": flat_post.item(),                           # unramped, posterior codes
            "flat_prior": flat_prior.item(),                         # unramped, prior draws
            "flat_mse": (sq_post / self.n_flat).mean().item(),       # mean (dE/dx-hat)^2 in the parent zones, codes
            "flat_prior_mse": (sq_prior / self.n_flat).mean().item(),
            "flat_ramp": float(self.flat_ramp),
        })
        return total, metrics
