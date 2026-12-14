"""
section_and_edge_terms.py (2026-11-18). EXPLORATORY, NOT A GATE RESULT.
Three optional additions to the 2D plane-stress loss, used through train/launch_section_and_edge_terms.py. The parent loss class is not
edited. Nothing is added to the model's state (no new buffers or parameters), so checkpoints load in the existing scorers.

  n_sec S > 0, tau_sec T   width-mean section force at S FIXED stations x-hat = 1/(S+1) .. S/(S+1) (the rule of the parent's 10
                           stations): sum_s (mean over the width of sigma_xx(x_s, y) - sigma_applied)^2 / (2 T^2) per coupon, batch
                           mean. Width points per station: the parent's n_width strip midpoints. The parent's own section term must
                           be off (--tau_section 1e6; it is then ~1e-12, computed but negligible, as in x33). In the logs,
                           terms.json and eval_*.json the "section" slot holds this term.
  n_edge N > 0             the parent's free-edge term (sigma_yy = sigma_xy = 0 on y = 0 and y = W_hat) with N random x per edge
                           instead of 20. The term is a SUM over points with --tau_edge per point, so N = 40 weighs 2 x N = 20.
  lam_ey L > 0             L x sum over n_ey random points of (dE/dy-hat)^2 per coupon, batch mean. In the project's tolerance
                           form L = 1 / (2 tau_ey^2): L 0.01 = tau_ey 7.07; tau_ey 0.1 = L 50.
New metrics: ey, ey_rms (RMS dE/dy-hat at the points), E_edge_ratio (E in the two outer width strips / width mean, at the stations),
E_min_sec, sxx_sd_width (SD of sigma_xx across the width at the stations).
With n_sec = n_edge = 0 and lam_ey = 0 the class behaves as its parent (no extra random numbers).
"""
import torch

__all__ = ["make_x48"]


def make_x48(Base, n_sec=0, tau_sec=0.0, n_edge=0, lam_ey=0.0, n_ey=100):
    n_sec, n_edge, n_ey = int(n_sec), int(n_edge), int(n_ey)
    tau_sec, lam_ey = float(tau_sec), float(lam_ey)
    if n_sec < 0 or n_edge < 0 or lam_ey < 0 or n_ey < 1:
        raise ValueError("x48: n_sec, n_edge, lam_ey must be >= 0 and n_ey >= 1")
    if n_sec > 0 and not tau_sec > 0:
        raise ValueError("x48: n_sec > 0 needs tau_sec > 0")

    class DICPlaneStressLossX48(Base):
        X48 = dict(n_sec=n_sec, tau_sec=tau_sec, n_edge=n_edge, lam_ey=lam_ey, n_ey=n_ey)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if n_sec > 0 and float(self.tau_section) < 1e5:
                raise ValueError(f"x48: n_sec replaces the parent's section term: pass --tau_section 1e6 (got {self.tau_section})")
            if n_sec > 0 and int(getattr(self, "section_random", 0)) > 0:
                raise ValueError("x48: n_sec needs --section_random 0")
            if n_sec > 0 and float(getattr(self, "tau_trac", 0.0)) > 0:
                raise ValueError("x48: n_sec and the pointwise traction (--tau_trac) together")
            if n_edge > 0:
                self.n_edge = n_edge
            print(f"[x48 loss] active: n_sec={n_sec} tau_sec={tau_sec:g} n_width={self.n_width} n_edge={self.n_edge} "
                  f"tau_edge={self.tau_edge:g} lam_ey={lam_ey:g} n_ey={n_ey} num_colloc={self.num_colloc} "
                  f"tau_interior={self.tau_interior:g} tau_section(parent)={self.tau_section:g} nu={self.nu:g}", flush=True)

        def x48_section_points(self, b):
            dev, dt = self.sensor_xy.device, self.sensor_xy.dtype
            nw = self.n_width
            xs = torch.linspace(0.0, 1.0, n_sec + 2, device=dev, dtype=dt)[1:-1]
            yw = (torch.arange(nw, device=dev, dtype=dt) + 0.5) / nw * self.W_hat
            p = torch.stack([xs.view(n_sec, 1).expand(n_sec, nw), yw.view(1, nw).expand(n_sec, nw)], dim=2)
            return p.reshape(1, n_sec * nw, 2).repeat(b, 1, 1)

        def x48_extra(self, vae, z):
            """The x48 terms alone (uses only _decode_grad and _stresses): (their sum or None, their metrics)."""
            b = z.shape[0]
            extra, new = None, {}
            if n_sec > 0:
                nw = self.n_width
                pts, ux, uy, e = self._decode_grad(vae, z, self.x48_section_points(b))
                sxx = self._stresses(ux, uy, e, pts)[0].reshape(b, n_sec, nw)
                sq = ((sxx.mean(dim=2) - self.sigma_applied) ** 2).sum(dim=1)          # (b,) sum over stations
                sec = (sq / (2.0 * tau_sec ** 2)).mean()
                extra = sec
                ed = e.detach().reshape(b, n_sec, nw)
                new.update(section=sec.item(), section_mse=(sq / n_sec).mean().item(),
                           sxx_sd_width=sxx.detach().std(dim=2).mean().item(),
                           E_edge_ratio=(ed[:, :, [0, nw - 1]].mean() / ed.mean()).item(), E_min_sec=ed.min().item())
            if lam_ey > 0:
                dev, dt = self.sensor_xy.device, self.sensor_xy.dtype
                r = torch.rand(b, n_ey, 2, device=dev, dtype=dt)
                p = torch.stack([r[:, :, 0], r[:, :, 1] * self.W_hat], dim=2)
                pts, ux, uy, e = self._decode_grad(vae, z, p)
                de = torch.autograd.grad(e, pts, grad_outputs=torch.ones_like(e), create_graph=True)[0][:, :, 1:2]
                sq = (de ** 2).sum(dim=(1, 2))                                         # (b,) sum over points
                ey = (lam_ey * sq).mean()
                extra = ey if extra is None else extra + ey
                new.update(ey=ey.item(), ey_rms=(sq / n_ey).mean().sqrt().item())
            return extra, new

        def residual(self, vae, z):
            total, metrics = super().residual(vae, z)
            extra, new = self.x48_extra(vae, z)
            if extra is not None:
                total = total + extra
                metrics.update(new)
                metrics["residual"] = total.item()
            return total, metrics

    return DICPlaneStressLossX48
