"""
clfm/nn/per_basis_shift_decoder.py (2026-11-17). NON-SHARED (per-basis) SHIFT decoder for the 2D trainers: the 2D counterpart of the
1D shift-DeepONet VAE1DS (october_30_x30/noise_sweep1d_x31r.py, --shift; Lanthaler, Molinaro, Hadorn & Mishra 2022, arXiv 2210.01074,
eq. 2.5), as asked on 17 Nov ("2D with shift decoder non shared").

Basis function k (k = 1..p) of the trunk is evaluated at its own moved and stretched coordinate along the coupon only:
    x'_k = a_k(z) x + g_k(z),   y'_k = y
with x the trainer's x-hat (0 to 1 over the gauge length), a_k = exp(1.5 tanh(.)), g_k = tanh(.) (the 1D class's limits, not tuned), and
(log a_k, g_k) from a network on the latent code, latent -> 128 -> 128 -> 2p (GELU), last layer initialised to zero, so a_k = 1, g_k = 0
and the model is the plain decoder at the start. As in 1D the same x'_k is used for every output field of basis k (ux, uy and E; with the
split trunk of the E(x) model the u trunk and the E trunk of basis k both get x'_k). y is not moved. Physics derivatives are taken with
respect to x through x'_k by autograd.
Cost: the trunk's hidden layers run once per basis function (activations b x n x p x h instead of b x n x h).
Only the plain trunks are handled (FCTrunk without Fourier features, SplitTrunk2D of FCTrunk + ETrunkX with K = 0) and not --fusion_onep;
anything else raises.
"""
import torch
from torch import nn

LOG_A, G_MAX = 1.5, 1.0


class SShiftNet(nn.Module):
    def __init__(self, latent, p, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2 * p))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return self.net(z)


def _per_basis(seq, xin, nf):
    """seq = a trunk's nn.Sequential [Linear, GELU, ..., Linear(h, p * nf), GELU, Rearrange]; xin (b, n, p, d) = the input of basis k in
    xin[:, :, k]. Returns (b, n, p, nf): basis k of the trunk evaluated at its own input (rows k * nf + f of the last Linear, as Rearrange
    'b n (i f) -> b n i f')."""
    layers = list(seq)
    h = xin
    for layer in layers[:-3]:
        h = layer(h)                                                   # hidden layers act on the last dim: (b, n, p, hidden)
    lin, act = layers[-3], layers[-2]
    if not isinstance(lin, nn.Linear) or not isinstance(act, nn.GELU) or type(layers[-1]).__name__ != "Rearrange":
        raise TypeError("sshift: unexpected trunk layout")
    p = h.shape[2]
    W = lin.weight.reshape(p, nf, -1); bb = lin.bias.reshape(p, nf)
    return act(torch.einsum("bnkj,kfj->bnkf", h, W) + bb)


def make_sshift(Base):
    """Subclass of the VAE class Base whose decoder evaluates basis k at x'_k = a_k(z) x + g_k(z)."""

    class SShiftVAE(Base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            if getattr(self, "fusion_onep", False):
                raise ValueError("sshift: not combinable with --fusion_onep")
            tr = self._trunk
            names = {type(m).__name__ for m in tr.modules()}
            if "FourierTrunk2D" in names or getattr(tr, "fourier", None) is not None:
                raise ValueError("sshift: plain trunks only (no Fourier features)")
            if type(tr).__name__ == "SplitTrunk2D" and tr.e_trunk.features.K != 0:
                raise ValueError("sshift: E trunk with cosine features is not handled")
            self._sshift_p = int(self._branch.output_proj.out_features)
            self._sshift = SShiftNet(self.latent_dim, self._sshift_p)   # created after the parent's modules: their weights are unchanged

        def warp_k(self, z):
            """z (b, l) -> a (b, p), g (b, p)."""
            la, g = self._sshift(z).chunk(2, dim=-1)
            return torch.exp(LOG_A * torch.tanh(la)), G_MAX * torch.tanh(g)

        def trunk_k(self, x, a, g):
            """x (b, n, 2) normalized; a, g (b, p) -> trunk output (b, n, p, 3) with basis k at (a_k x + g_k, y)."""
            xk = a[:, None, :] * x[..., 0:1] + g[:, None, :]                       # (b, n, p)
            yk = x[..., 1:2].expand_as(xk)
            tr = self._trunk
            if type(tr).__name__ == "SplitTrunk2D":
                u = _per_basis(tr.u_trunk.net, torch.stack([xk, yk], dim=-1), 2)
                e = _per_basis(tr.e_trunk.net, xk.unsqueeze(-1), 1)               # K = 0: the E trunk's features are x itself
                return torch.cat([u, e], dim=-1)
            return _per_basis(tr.net, torch.stack([xk, yk], dim=-1), 3)

        def decode(self, z, x):                                                   # x (b, n, 2) in the trainer's coordinates
            x = self.grid.normalize(x)
            a, g = self.warp_k(z)
            t = self.trunk_k(x, a, g)
            return torch.einsum("bi,bnif->bnf", self._branch(z), t) + self._bias

    SShiftVAE.__name__ = f"SShift{Base.__name__}"
    return SShiftVAE


def has_sshift(state_dict):
    return any(k.startswith("_sshift.") for k in state_dict)
