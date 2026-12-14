"""
Plane-stress loss for the FunctionalVAE on real DIC windows (Step 3 of the 2026-09-30 spec).

Model coordinates: x = axial, y = transverse, both scaled by ONE length L_ref (window length),
so the domain is [0, 1] x [0, W_hat] with W_hat = W / L_ref. Decoded fields: (ux, uy, E), all
dimensionless: ux, uy are load slopes ghat = g * EA_ref / L_ref and E = EA / EA_ref, so the
section-mean axial stress is sigma_applied = 1.0 under the 1D normalization.

Interface used by FunctionalVAE.training_step: reconstruction(vae, z, x, u_true) -> (loss, metrics);
residual(vae, z) -> (loss, metrics); validate(vae, u, x) -> dict.

Observation tensor u_true: (batch, n_sensors, 6) packed by dic_preprocess_2d.pack_observation:
channels [ghat_x, ghat_y, valid, s2_xx, s2_yy, s2_xy]. Sensors are the row-major flattening of an
(nx, ny) grid with spacing h = 1 / (nx - 1) in both directions (sensor_grid).

Reconstruction: one discrete strain operator D (2-point forward differences, spacing h):
    exx[i, j]   = (ux[i+1, j] - ux[i, j]) / h            at (i + 1/2, j)
    eyy[i, j]   = (uy[i, j+1] - uy[i, j]) / h            at (i, j + 1/2)
    gamma[i, j] = (ux[i, j+1] - ux[i, j]) / h + (uy[i+1, j] - uy[i, j]) / h
Its null space is exactly the three rigid modes ux = a + c y, uy = b - c x (tested); a
cell-averaged stencil would also annihilate checkerboards, so it is not used. A strain term
is used only if every pixel in its stencil is valid.
    rec = 0.5 * sum_c sum_valid (D_c(u_dec - ghat))^2 / s_c^2, summed over sensors, batch mean.
This is the Gaussian negative log-likelihood IF the strain noise were white in space with
per-component variance s_c^2; under that reading kld_weight = 1 is the nominal ELBO weight. It
IGNORES the strong spatial correlation found in Step 0 R5/R9 (displacement AC 0.94 at lag 1;
strain AC < 0.1 only from lag 2-3), so the effective number of independent observations is
smaller than the count of valid stencils and rec is over-confident by that factor.

Residual (autograd, reusing clfm.utils.grad as MaterialsLoss does). Each physics term is a sum over
its points of r^2 / (2 tau^2) per specimen, averaged over the batch (2026-09-30: tolerances,
not init-calibrated weights); the tau are in the units of the residual (stress / length for the
interior, stress for section and edge):
  interior: plane-stress equilibrium r1 = d(sigma_xx)/dx + d(sigma_xy)/dy, r2 = d(sigma_xy)/dx +
            d(sigma_yy)/dy at num_colloc random collocation points; sum (r1^2 + r2^2) / (2 tau_int^2);
  section:  at n_stations axial stations, width mean (n_width >= 20 points) of sigma_xx minus
            sigma_applied (default 1.0, not the synthetic 1.5); sum / (2 tau_sec^2); section_random = N > 0
            uses N random stations in [0, 1] per specimen, resampled every call (FX1);
  edge:     sigma_yy and sigma_xy on both lateral edges y = 0 and y = W_hat at 2 n_edge points;
            sum (sigma_yy^2 + sigma_xy^2) / (2 tau_edge^2);
  gauge:    gauge_weight * [(mean ux)^2 + (mean uy)^2 + (mean 0.5 (dux/dy - duy/dx))^2] at the sensors.
Metrics also report the raw mean-square residuals (*_mse) for diagnostics.
No Dirichlet clamp and no end traction: the window's axial ends are cuts, not coupon ends.
"""
from typing import Dict, Tuple

import torch
from torch import nn, Tensor

from clfm.utils import grad

__all__ = ["DICPlaneStressLoss", "sensor_grid", "strain_operator", "stencil_valid"]


# ---------------------------------------------------------------------------
# sensor grid and discrete strain operator
# ---------------------------------------------------------------------------

def sensor_grid(nx: int, ny: int, W_hat: float) -> Tuple[Tensor, Tensor]:
    """(X, Y) coordinate arrays of shape (nx, ny): x in [0, 1] with spacing h = 1/(nx-1),
    y = j * h, j = 0..ny-1. W_hat must equal (ny - 1) * h (checked by DICPlaneStressLoss)."""
    h = 1.0 / (nx - 1)
    x = torch.arange(nx, dtype=torch.get_default_dtype()) * h
    y = torch.arange(ny, dtype=torch.get_default_dtype()) * h
    return torch.meshgrid(x, y, indexing="ij")


def strain_operator(ux: Tensor, uy: Tensor, h: float) -> Tuple[Tensor, Tensor, Tensor]:
    """Forward-difference strains of fields (batch, nx, ny).
    Returns exx (b, nx-1, ny), eyy (b, nx, ny-1), gamma_xy (b, nx-1, ny-1)."""
    exx = (ux[:, 1:, :] - ux[:, :-1, :]) / h
    eyy = (uy[:, :, 1:] - uy[:, :, :-1]) / h
    gxy = (ux[:, :-1, 1:] - ux[:, :-1, :-1]) / h + (uy[:, 1:, :-1] - uy[:, :-1, :-1]) / h
    return exx, eyy, gxy


def stencil_valid(mask: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Per-term validity: every pixel of the stencil valid. mask: (batch, nx, ny) bool."""
    vxx = mask[:, 1:, :] & mask[:, :-1, :]
    vyy = mask[:, :, 1:] & mask[:, :, :-1]
    vxy = mask[:, :-1, :-1] & mask[:, :-1, 1:] & mask[:, 1:, :-1]
    return vxx, vyy, vxy


# ---------------------------------------------------------------------------
# loss
# ---------------------------------------------------------------------------

class DICPlaneStressLoss(nn.Module):
    """See module docstring. Channel layout must match dic_preprocess_2d.pack_observation."""

    CH_UX, CH_UY, CH_MASK = 0, 1, 2
    CH_S2 = slice(3, 6)

    def __init__(
        self,
        nx: int,
        ny: int,
        W_hat: float,
        nu: float = 0.387,
        sigma_applied: float = 1.0,
        num_colloc: int = 200,
        n_stations: int = 10,
        n_width: int = 20,
        n_edge: int = 20,
        tau_interior: float = 0.01,
        tau_section: float = 0.01,
        tau_edge: float = 0.01,
        gauge_weight: float = 1.0,
        colloc_margin: float = 0.0,
        section_random: int = 0,
        nu_mode: str = "fixed",
    ):
        super().__init__()
        if n_width < 20:
            raise ValueError("section stress needs at least 20 width points")
        if not (0.0 <= colloc_margin < 0.5):
            raise ValueError(f"colloc_margin={colloc_margin} must be in [0, 0.5)")
        if nu_mode not in ("fixed", "global", "x"):
            raise ValueError(f"nu_mode={nu_mode!r} must be 'fixed', 'global' or 'x'")
        if int(section_random) < 0:
            raise ValueError(f"section_random={section_random} must be >= 0")
        self.nx, self.ny = int(nx), int(ny)
        self.h = 1.0 / (self.nx - 1)
        if abs((self.ny - 1) * self.h - W_hat) > 1e-6:
            raise ValueError(
                f"W_hat={W_hat} must equal (ny-1)*h={(self.ny - 1) * self.h}: one length scale for both axes"
            )
        self.W_hat = float(W_hat)
        self.nu = float(nu)
        self.sigma_applied = float(sigma_applied)
        self.num_colloc = int(num_colloc)
        self.n_stations, self.n_width, self.n_edge = int(n_stations), int(n_width), int(n_edge)
        self.tau_interior = float(tau_interior)
        self.tau_section = float(tau_section)
        self.tau_edge = float(tau_edge)
        self.gauge_weight = float(gauge_weight)
        self.colloc_margin = float(colloc_margin)
        self.section_random = int(section_random)
        # NU3 (2026-10-06): learned Poisson ratio. "fixed" (default) = the constant self.nu, no new parameters.
        # "global" = one learned scalar; "x" = nu(xhat) from a small network of xhat only, shared by all coupons. Both are
        # nu = NU_LO + (NU_HI - NU_LO) sigmoid(logit0 + .), initialised exactly at self.nu (raw 0 / zero last layer).
        self.nu_mode = nu_mode
        if nu_mode != "fixed":
            p0 = (self.nu - self.NU_LO) / (self.NU_HI - self.NU_LO)
            self.nu_logit0 = float(torch.logit(torch.tensor(p0, dtype=torch.float64)))
        if nu_mode == "global":
            self.nu_raw = nn.Parameter(torch.zeros(()))
        elif nu_mode == "x":
            self.nu_net = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.nu_net[-1].weight); nn.init.zeros_(self.nu_net[-1].bias)

        X, Y = sensor_grid(self.nx, self.ny, self.W_hat)
        self.register_buffer("sensor_xy", torch.stack([X.ravel(), Y.ravel()], dim=1))  # (n, 2)
        # fixed section quadrature: stations strictly inside the window, midpoint rule across the width
        xs = torch.linspace(0.0, 1.0, self.n_stations + 2)[1:-1]
        yw = (torch.arange(self.n_width, dtype=torch.get_default_dtype()) + 0.5) / self.n_width * self.W_hat
        SX, SY = torch.meshgrid(xs, yw, indexing="ij")
        self.register_buffer("section_xy", torch.stack([SX.ravel(), SY.ravel()], dim=1))  # (S*Wn, 2)

    # ------------------------------------------------------------------ helpers
    def sensor_coords(self) -> Tensor:
        return self.sensor_xy.clone()

    NU_LO, NU_HI = 0.05, 0.49

    def nu_field(self, pts):
        """Poisson ratio at points pts (b, n, 2) -> (b, n, 1); depends on xhat only (pts[..., 0])."""
        if self.nu_mode == "fixed":
            return torch.full_like(pts[..., 0:1], self.nu)
        if self.nu_mode == "global":
            a = self.nu_logit0 + self.nu_raw.to(pts.dtype) + torch.zeros_like(pts[..., 0:1])
        else:
            a = self.nu_logit0 + self.nu_net(pts[..., 0:1])
        return self.NU_LO + (self.NU_HI - self.NU_LO) * torch.sigmoid(a)

    def _stresses(self, ux, uy, e, pts):
        ux_x, ux_y = grad(ux, pts).chunk(2, dim=2)
        uy_x, uy_y = grad(uy, pts).chunk(2, dim=2)
        nu = self.nu if self.nu_mode == "fixed" else self.nu_field(pts)       # fixed: the original float path
        c = e / (1.0 - nu ** 2)
        sxx = c * (ux_x + nu * uy_y)
        syy = c * (uy_y + nu * ux_x)
        sxy = e / (2.0 * (1.0 + nu)) * (ux_y + uy_x)
        return sxx, syy, sxy, ux_y, uy_x

    def _decode_grad(self, vae, z, pts):
        pts = pts.detach().clone().requires_grad_(True)
        ux, uy, e = vae.decode(z, pts).chunk(3, dim=2)
        return pts, ux, uy, e

    # ------------------------------------------------------------- reconstruction
    def rec_from_decoded(self, f_dec: Tensor, x: Tensor, u_true: Tensor) -> Tuple[Tensor, Dict]:
        """rec for an already-decoded field f_dec (batch, n, >=2) at sensors x (batch, n, 2)."""
        b = f_dec.shape[0]
        if not torch.allclose(x[0], self.sensor_xy.to(x.dtype), atol=1e-6):
            raise ValueError("x must be the loss's sensor grid (row-major (nx, ny))")
        ux = f_dec[:, :, 0].reshape(b, self.nx, self.ny)
        uy = f_dec[:, :, 1].reshape(b, self.nx, self.ny)
        gx = u_true[:, :, self.CH_UX].reshape(b, self.nx, self.ny)
        gy = u_true[:, :, self.CH_UY].reshape(b, self.nx, self.ny)
        mask = u_true[:, :, self.CH_MASK].reshape(b, self.nx, self.ny) > 0.5
        s2 = u_true[:, 0, self.CH_S2]                                   # (b, 3), per specimen
        exx, eyy, gxy = strain_operator(ux - gx, uy - gy, self.h)
        vxx, vyy, vxy = stencil_valid(mask)
        # invalid stencils are zeroed AFTER differencing: filled values at invalid pixels never
        # enter any term (every term touching them is dropped)
        qxx = (exx ** 2 * vxx).sum(dim=(1, 2)) / s2[:, 0]
        qyy = (eyy ** 2 * vyy).sum(dim=(1, 2)) / s2[:, 1]
        qxy = (gxy ** 2 * vxy).sum(dim=(1, 2)) / s2[:, 2]
        rec = 0.5 * (qxx + qyy + qxy).mean()
        n_terms = (vxx.sum() + vyy.sum() + vxy.sum()).item() / b
        metrics = {
            "rec_xx": (0.5 * qxx).mean().item(),
            "rec_yy": (0.5 * qyy).mean().item(),
            "rec_xy": (0.5 * qxy).mean().item(),
            "rec_per_term": rec.item() / max(n_terms, 1.0),   # ~0.5 when residuals match s_c
            "n_stencils": n_terms,                             # valid stencils per specimen (batch mean)
        }
        return rec, metrics

    def reconstruction(self, vae, z: Tensor, x: Tensor, u_true: Tensor) -> Tuple[Tensor, Dict]:
        return self.rec_from_decoded(vae.decode(z, x), x, u_true)

    # ------------------------------------------------------------------ residual
    def residual(self, vae, z: Tensor) -> Tuple[Tensor, Dict]:
        b = z.shape[0]
        dev = self.sensor_xy.device
        dt = self.sensor_xy.dtype

        # interior equilibrium at random collocation points. With colloc_margin = 0 (default) this is
        # byte-for-byte the original call; margin > 0 restricts x to [m, 1-m] (E1, 2026-10-02) so the
        # unconditioned window ends never enter the interior term. y is unrestricted (full [0, W_hat]).
        if self.colloc_margin > 0.0:
            m = self.colloc_margin
            xcol = m + torch.rand(b, self.num_colloc, 1, device=dev, dtype=dt) * (1.0 - 2.0 * m)
            ycol = torch.rand(b, self.num_colloc, 1, device=dev, dtype=dt) * self.W_hat
            colloc = torch.cat([xcol, ycol], dim=2)
        else:
            colloc = vae.grid.sample(b * self.num_colloc).reshape(b, self.num_colloc, 2).to(dt)
        pts, ux, uy, e = self._decode_grad(vae, z, colloc)
        sxx, syy, sxy, _, _ = self._stresses(ux, uy, e, pts)
        sxx_x = grad(sxx, pts)[:, :, 0:1]
        syy_y = grad(syy, pts)[:, :, 1:2]
        sxy_x, sxy_y = grad(sxy, pts).chunk(2, dim=2)
        r1 = sxx_x + sxy_y
        r2 = sxy_x + syy_y
        interior_sq = (r1 ** 2 + r2 ** 2).sum(dim=(1, 2))                        # (b,) sum over points
        interior = (interior_sq / (2.0 * self.tau_interior ** 2)).mean()

        # section stress: width mean of sigma_xx at each station equals sigma_applied. section_random = 0
        # (default): the n_stations fixed stations, byte-for-byte the original. section_random = N > 0 (FX1, 
        # 2026-10-06): N random xhat in [0, 1] per specimen, resampled every call, same width points and the same
        # per-station normalization (sum over stations / (2 tau_sec^2)).
        if self.section_random > 0:
            n_st = self.section_random
            yw = (torch.arange(self.n_width, device=dev, dtype=dt) + 0.5) / self.n_width * self.W_hat
            xs = torch.rand(b, n_st, 1, device=dev, dtype=dt).expand(b, n_st, self.n_width)
            sec = torch.stack([xs, yw.expand(b, n_st, self.n_width)], dim=3).reshape(b, n_st * self.n_width, 2)
        else:
            n_st = self.n_stations
            sec = self.section_xy.unsqueeze(0).repeat(b, 1, 1)
        pts, ux, uy, e = self._decode_grad(vae, z, sec)
        sxx, _, _, _, _ = self._stresses(ux, uy, e, pts)
        sxx_mean = sxx.reshape(b, n_st, self.n_width).mean(dim=2)              # (b, S)
        section_sq = ((sxx_mean - self.sigma_applied) ** 2).sum(dim=1)          # (b,) sum over stations
        section = (section_sq / (2.0 * self.tau_section ** 2)).mean()

        # free lateral edges y = 0 and y = W_hat
        xe = torch.rand(b, self.n_edge, 1, device=dev, dtype=dt)
        edge_pts = torch.cat([
            torch.cat([xe, torch.zeros_like(xe)], dim=2),
            torch.cat([xe, torch.full_like(xe, self.W_hat)], dim=2),
        ], dim=1)
        pts, ux, uy, e = self._decode_grad(vae, z, edge_pts)
        _, syy, sxy, _, _ = self._stresses(ux, uy, e, pts)
        edge_sq = (syy ** 2 + sxy ** 2).sum(dim=(1, 2))                          # (b,) sum over 2 n_edge points
        edge = (edge_sq / (2.0 * self.tau_edge ** 2)).mean()

        # gauge: mean translation and mean rotation of the decoded field at the sensors
        sens = self.sensor_xy.unsqueeze(0).repeat(b, 1, 1)
        pts, ux, uy, e = self._decode_grad(vae, z, sens)
        ux_y = grad(ux, pts)[:, :, 1:2]
        uy_x = grad(uy, pts)[:, :, 0:1]
        rot = 0.5 * (ux_y - uy_x)
        gauge_raw = torch.mean(ux.mean(dim=1) ** 2 + uy.mean(dim=1) ** 2 + rot.mean(dim=1) ** 2)
        gauge = self.gauge_weight * gauge_raw

        total = interior + section + edge + gauge
        metrics = {
            "residual": total.item(),
            "interior": interior.item(),
            "section": section.item(),
            "edge": edge.item(),
            "gauge": gauge.item(),
            "interior_mse": (interior_sq / self.num_colloc).mean().item(),
            "section_mse": (section_sq / n_st).mean().item(),
            "edge_mse": (edge_sq / (2 * self.n_edge)).mean().item(),
            "E_min_colloc": e.detach().min().item(),
        }
        if self.nu_mode != "fixed":
            metrics["nu_mean_colloc"] = self.nu_field(colloc).detach().mean().item()
        return total, metrics

    # ------------------------------------------------------------------ validate
    @torch.no_grad()
    def _encode_mu(self, vae, u):
        mu, _ = vae.encode(u)
        return mu

    def validate(self, vae, u: Tensor, x: Tensor, *args) -> Dict[str, float]:
        """Held-out metrics with z = mu (no sampling). Only to be called outside fit."""
        mu = self._encode_mu(vae, u)
        with torch.no_grad():
            rec, rm = self.rec_from_decoded(vae.decode(mu, x), x, u)
        with torch.enable_grad():
            res, m = self.residual(vae, mu)
        out = {"val_rec": rec.item(), "val_residual": res.item()}
        out.update({f"val_{k}": v for k, v in rm.items()})
        out.update({f"val_{k}": v for k, v in m.items() if k != "residual"})
        return out
