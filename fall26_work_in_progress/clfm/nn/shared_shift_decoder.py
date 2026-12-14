"""
clfm/nn/shared_shift_decoder.py (2026-11-17). SHARED-SHIFT decoder for the 2D trainers, the 2D counterpart of the 1D VAE1DG
(october_30_x30/noise_sweep1d_x39d.py, --gshift).

The decoder is evaluated at ONE moved and stretched coordinate per coupon, along the coupon only:
    x' = a(z) (x - 0.5) + 0.5 + g(z),   y' = y
with x the trainer's own x-hat (0 to 1 over the gauge length: the sensor window; RectangularGrid low 0, high 1, so the trunk sees the same
number), a in [1 / max_scale, max_scale] = [1/2, 2] (stretch about the middle of the gauge length), g in [-max_shift, max_shift] =
[-0.2, 0.2] (fraction of the gauge length). The same x' for every basis function and every output field (ux, uy, E), for the E(x) model
(split trunk: the E trunk gets x' too) and the E(x, y) model. a and g come from a network on the latent code, latent -> 128 -> 128 -> 2
(GELU), last layer initialised to zero, so a = 1, g = 0 and the model is the plain decoder at the start (as the 1D class:
a = exp(log(max_scale) tanh(.)), g = max_shift tanh(.)). Physics derivatives are taken with respect to x, through x', by autograd.
Limits are the 1D ones and are not tuned.
"""
import math

import torch
from torch import nn

MAX_SCALE, MAX_SHIFT, XC = 2.0, 0.2, 0.5


class ShiftNet(nn.Module):
    def __init__(self, latent, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return self.net(z)


def make_gshift(Base, max_scale=MAX_SCALE, max_shift=MAX_SHIFT):
    """Subclass of the VAE class Base whose decode is evaluated at the shared moved and stretched x'."""

    class GShiftVAE(Base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self._gshift = ShiftNet(self.latent_dim)                  # created after the parent's modules: their weights are unchanged
            self.gshift_log_scale = math.log(max_scale); self.gshift_max = float(max_shift)

        def warp(self, z):
            """z (b, l) -> stretch a (b,) and shift g (b,)."""
            la, g = self._gshift(z).unbind(-1)
            return torch.exp(self.gshift_log_scale * torch.tanh(la)), self.gshift_max * torch.tanh(g)

        def decode(self, z, x):                                       # x (b, n, 2) in the trainer's coordinates (x-hat, y-hat)
            a, g = self.warp(z)
            xp = a[:, None] * (x[..., 0] - XC) + XC + g[:, None]
            return super().decode(z, torch.stack([xp, x[..., 1]], dim=-1))

    GShiftVAE.__name__ = f"GShift{Base.__name__}"
    return GShiftVAE


def has_gshift(state_dict):
    return any(k.startswith("_gshift.") for k in state_dict)
