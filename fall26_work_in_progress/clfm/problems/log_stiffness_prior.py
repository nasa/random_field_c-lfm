"""
log_stiffness_prior.py (2026-11-23). EXPLORATORY, NOT A GATE RESULT.
A saturating (Lorentzian / Student-t "log") prior on the stiffness field, as a class wrapper in the manner of clfm/problems/stiffness_priors.py
(which is NOT imported and NOT changed). Used through train/train_log_prior.py. Nothing is added to the model's state or to the
loss object (no buffers, parameters or attributes), so checkpoints load in the existing scorers.

Per coupon, dA over the coupon in the loss's own coordinates (x-hat in [0, 1], y-hat in [0, W_hat]), g2 = (dE/dx-hat)^2 + (dE/dy-hat)^2:
    J_log = integral of  (sigma^2 / 2) x log(1 + g2 / sigma^2)  dA          computed as 0.5 * sigma**2 * torch.log1p(g2 / sigma**2)
    term  = lam x J_log, per coupon, batch mean (the data term is 1/2 x the mean over coupons of chi2)
For an E(x) model dE/dy-hat is zero, so g2 = (dE/dx-hat)^2. No region mask: the whole coupon.
Its pull on a gradient of size g is lam x g / (1 + g^2 / sigma^2): about g for g << sigma, largest (sigma / 2) at g = sigma, sigma^2 / g beyond.
Quadrature as in stiffness_priors.py: nqx x nqy equal cells over the coupon, one uniformly random point in each, drawn fresh at every call;
J = W_hat x mean over the points.
Metrics (floats; epoch log, terms.json "residual_metrics", eval_*.json): J_log (unweighted, batch mean), pen_log = lam x J_log (what was added),
J_tv_mon = the smoothed total variation of stiffness_priors.py (integral of sqrt(g2 + 0.01^2) - 0.01) at the SAME points, for comparison with the TV
runs only: it is never added to the loss.
With lam = 0 the class is its parent (no extra decode, no extra random numbers).
"""
import torch

__all__ = ["make_pb56log", "log_functional"]
TV_EPS_MON = 0.01


def log_functional(gx, gy, area, sigma):
    """(b, n) gradients of E at n quadrature points of equal weight -> J_log (b,)."""
    g2 = gx ** 2 + gy ** 2
    return area * (0.5 * (sigma ** 2) * torch.log1p(g2 / (sigma ** 2))).mean(dim=1)


def make_pb56log(Base, lam=0.0, sigma=0.7, nq=(24, 8)):
    lam, sigma = float(lam), float(sigma); nqx, nqy = int(nq[0]), int(nq[1])
    if lam < 0 or not sigma > 0 or nqx < 1 or nqy < 1:
        raise ValueError("pb56log: lam must be >= 0, sigma > 0 and nq two integers >= 1")
    active = lam > 0

    class DICPlaneStressLossPB56Log(Base):
        PB56LOG = dict(lam=lam, sigma=sigma, nq=(nqx, nqy))

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if active:
                print(f"[pb56log loss] active: lam={lam:g} x integral of (sigma^2 / 2) log(1 + |grad E|^2 / sigma^2) dA, sigma={sigma:g}; "
                      f"{nqx} x {nqy} = {nqx * nqy} stratified random points per coupon and call; W_hat={float(self.W_hat):.4f}; no total-variation term", flush=True)

        def pb56log_points(self, b):
            dev, dt = self.sensor_xy.device, self.sensor_xy.dtype
            r = torch.rand(b, nqx, nqy, 2, device=dev, dtype=dt)
            x = (torch.arange(nqx, device=dev, dtype=dt).view(1, nqx, 1) + r[..., 0]) / nqx
            y = (torch.arange(nqy, device=dev, dtype=dt).view(1, 1, nqy) + r[..., 1]) / nqy * self.W_hat
            return torch.stack([x, y], dim=3).reshape(b, nqx * nqy, 2)

        def pb56log_extra(self, vae, z):
            """The term alone: (term or None, metrics)."""
            if not active:
                return None, {}
            b = z.shape[0]
            pts, _, _, e = self._decode_grad(vae, z, self.pb56log_points(b))
            g = torch.autograd.grad(e, pts, grad_outputs=torch.ones_like(e), create_graph=True)[0].reshape(b, nqx * nqy, 2)
            j = log_functional(g[..., 0], g[..., 1], float(self.W_hat), sigma)
            pen = (lam * j).mean()
            with torch.no_grad():
                g2 = g[..., 0] ** 2 + g[..., 1] ** 2
                jtv = float(self.W_hat) * (torch.sqrt(g2 + TV_EPS_MON ** 2) - TV_EPS_MON).mean(dim=1)
            return pen, dict(J_log=j.mean().item(), pen_log=pen.item(), J_tv_mon=jtv.mean().item())

        def residual(self, vae, z):
            total, metrics = super().residual(vae, z)
            extra, new = self.pb56log_extra(vae, z)
            metrics.update(new)
            if extra is not None:
                total = total + extra
                metrics["residual"] = total.item()
            return total, metrics

    DICPlaneStressLossPB56Log.__name__ = "DICPlaneStressLossPB56Log" if active else Base.__name__
    return DICPlaneStressLossPB56Log
