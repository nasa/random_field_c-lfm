"""
DICPlaneStressLossX32Flat + pointwise ("uniform") traction at the section stations (x33, 2026-11-06).
EXPLORATORY. Used through scripts/dic_2d/train_dic_2d_x33_trac.py, which sets TAU_TRAC / TRAC_WIDTH before the x32 trainer
builds the loss (the x32 trainer's build() passes only the x32 keyword arguments).

tau_trac T > 0: at the same n_stations stations as the section term (x-hat = 1/11 .. 10/11), sigma_xx = sigma_applied at every
point across the width, not only on average:
    trac = sum_s sum_j (sigma_xx(x_s, y_sj) - sigma_applied)^2 / (2 T^2)   per specimen, batch mean,
y_sj stratified random (one point in each of trac_width equal strips of [0, W_hat]), drawn fresh every call. The width-average
section term must be switched off by the caller (tau_section >= 1e5; then it is ~1e-12, computed but negligible).
Reporting in pointwise mode: metrics["section"] = this traction term (the BC that replaces the section force), section_mse =
mean (sigma_xx - 1)^2 over the points, section_avg_mse = mean over stations of (width-mean sigma_xx - 1)^2 (what the old
section term penalised), trac_sd_width = mean over stations of the SD of sigma_xx across the width.
A uniform offset d costs n_stations * trac_width * d^2 / (2 T^2) here and n_stations * d^2 / (2 tau_section^2) under the section
term: T = tau_section * sqrt(trac_width) (0.0447 for 0.01 and 20) matches the section force for a uniform offset.
T = 0 (default): DICPlaneStressLossX32Flat exactly (no extra random numbers).
"""
import torch

from clfm.problems.flat_plate_prior_loss import DICPlaneStressLossX32Flat

__all__ = ["DICPlaneStressLossX33Trac"]


class DICPlaneStressLossX33Trac(DICPlaneStressLossX32Flat):
    TAU_TRAC = 0.0          # set by the launcher before the trainer builds the loss
    TRAC_WIDTH = 20

    def __init__(self, *args, tau_trac=None, trac_width=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tau_trac = float(self.TAU_TRAC if tau_trac is None else tau_trac)
        self.trac_width = int(self.TRAC_WIDTH if trac_width is None else trac_width)
        if self.tau_trac < 0 or self.trac_width < 1:
            raise ValueError("tau_trac must be >= 0 and trac_width >= 1")
        if self.tau_trac > 0 and self.tau_section < 1e5:
            raise ValueError(f"tau_trac {self.tau_trac} replaces the width-average section term: pass --tau_section 1e6 "
                             f"(got {self.tau_section})")

    def trac_points(self, b):
        dev, dt = self.sensor_xy.device, self.sensor_xy.dtype
        S, n = self.n_stations, self.trac_width
        xs = torch.linspace(0.0, 1.0, S + 2, device=dev, dtype=dt)[1:-1]                  # the section term's stations
        y = (torch.arange(n, device=dev, dtype=dt) + torch.rand(b, S, n, device=dev, dtype=dt)) / n * self.W_hat
        x = xs.view(1, S, 1).expand(b, S, n)
        return torch.stack([x, y], dim=3).reshape(b, S * n, 2)

    def residual(self, vae, z):
        total, metrics = super().residual(vae, z)
        if self.tau_trac <= 0.0:
            return total, metrics
        b = z.shape[0]
        pts, ux, uy, e = self._decode_grad(vae, z, self.trac_points(b))
        sxx, _, _, _, _ = self._stresses(ux, uy, e, pts)
        r = sxx - self.sigma_applied                                                     # (b, S n, 1)
        sq = (r ** 2).sum(dim=(1, 2))                                                    # (b,)
        trac = (sq / (2.0 * self.tau_trac ** 2)).mean()
        total = total + trac
        rs = r.reshape(b, self.n_stations, self.trac_width)
        metrics.update({
            "residual": total.item(),
            "section": trac.item(),
            "section_mse": (sq / (self.n_stations * self.trac_width)).mean().item(),
            "section_avg_mse": (rs.mean(dim=2) ** 2).mean().item(),
            "trac_sd_width": rs.std(dim=2).mean().item(),
        })
        return total, metrics
