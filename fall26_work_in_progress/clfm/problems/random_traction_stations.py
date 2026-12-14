"""
clfm/problems/random_traction_stations.py (2026-11-17). Random stations for the x33 uniform-traction term (E(x, y) runs).
x33 (DICPlaneStressLossX33Trac) puts the traction points at the n_stations = 10 FIXED stations x-hat = 1/11 .. 10/11, about one weld width
apart, so a weld can sit between them. Here the stations are N random x-hat in [0, 1] per coupon, redrawn every call; across the width
the points stay stratified random as in x33 (one in each of trac_width equal strips). The term keeps x33's form,
    trac = sum over stations s and width points j of (sigma_xx(x_s, y_sj) - sigma_applied)^2 / (2 T^2)   per coupon, batch mean,
a SUM: the tolerance per station is unchanged and N = 50 stations weigh 5 times the 10 fixed ones. Reported metrics as x33
(section_avg_mse = mean over the N stations of (width-mean sigma_xx - 1)^2).
"""
import torch


def make_trac_random(Base, n_random):
    """Base = DICPlaneStressLossX33Trac. Same residual as x33 with the traction points at N random stations."""
    N = int(n_random)
    Grand = Base.__mro__[1]                                  # DICPlaneStressLossX32Flat: the x32 terms (section term off via tau_section)

    class TracRandom(Base):
        def trac_points(self, b):
            dev, dt = self.sensor_xy.device, self.sensor_xy.dtype
            n = self.trac_width
            y = (torch.arange(n, device=dev, dtype=dt) + torch.rand(b, N, n, device=dev, dtype=dt)) / n * self.W_hat
            x = torch.rand(b, N, 1, device=dev, dtype=dt).expand(b, N, n)
            return torch.stack([x, y], dim=3).reshape(b, N * n, 2)

        def residual(self, vae, z):
            total, metrics = Grand.residual(self, vae, z)
            b = z.shape[0]
            pts, ux, uy, e = self._decode_grad(vae, z, self.trac_points(b))
            sxx, _, _, _, _ = self._stresses(ux, uy, e, pts)
            r = sxx - self.sigma_applied
            sq = (r ** 2).sum(dim=(1, 2))
            trac = (sq / (2.0 * self.tau_trac ** 2)).mean()
            total = total + trac
            rs = r.reshape(b, N, self.trac_width)
            metrics.update({"residual": total.item(), "section": trac.item(), "section_mse": (sq / (N * self.trac_width)).mean().item(),
                            "section_avg_mse": (rs.mean(dim=2) ** 2).mean().item(), "trac_sd_width": rs.std(dim=2).mean().item(), "trac_stations": N})
            return total, metrics

    TracRandom.__name__ = Base.__name__
    return TracRandom
