"""
stiffness_priors.py (2026-11-20). EXPLORATORY, NOT A GATE RESULT.
Three optional priors on the stiffness field E(x, y) for the L-curve weight sweeps, used through scripts/dic_2d/train_dic_2d_x56.py
(a launcher in front of the x53 launcher). No existing file is edited. Nothing is added to the model's state or to the loss object
(no buffers, parameters or new attributes), so checkpoints load in the existing scorers.

Per coupon, with dA over the coupon in the loss's own coordinates (x-hat in [0, 1], y-hat in [0, W_hat]) and grad = (d/dx-hat, d/dy-hat):
    J_tv = integral of ( sqrt(|grad E|^2 + eps^2) - eps ) dA     smoothed (Charbonnier) total variation with the 2D gradient norm
    J_h1 = integral of |grad E|^2 dA                             H1 smoothness
    J_ey = integral of (dE/dy-hat)^2 dA                          flatness across the width
    term = lam_tv J_tv + lam_h1 J_h1 + lam_ey J_ey               per coupon, batch mean (the data term is 1/2 x the mean over coupons
                                                                 of chi2, so a weight is "penalty per unit J against half a chi2")
The "- eps" only removes the constant eps x W_hat from J_tv (a flat field then has J_tv = 0); the gradient is that of
sum sqrt(|grad E|^2 + eps^2). Where |grad E| >> eps the integrand is |grad E| (a step costs its height whatever its sharpness); where
|grad E| << eps it is |grad E|^2 / (2 eps) (small ripples are charged quadratically).

Quadrature: nqx x nqy equal cells over the coupon, one uniformly random point in each cell, drawn fresh at every call (stratified
Monte Carlo: unbiased, no fixed grid for the network to wiggle between). J = W_hat x mean over the points.

lam_ey against x48's --x48_lamey L (L x sum over n_ey random points of (dE/dy-hat)^2):  lam_ey = L x n_ey / W_hat  (printed at start).

Metrics (floats, in the epoch log, terms.json "residual_metrics" and eval_*.json): J_tv, J_h1, J_ey = the UNWEIGHTED functionals
(batch mean), x56_pen = the weighted sum that was added. With monitor=True and all weights 0 the three J are computed without a graph
and nothing is added to the loss: the L-curve's axis for a sweep over another weight. That costs one decode and draws random numbers,
so such a run has the same loss as its base run but not the same random stream.
With every weight 0 and monitor off the class is its parent (no extra random numbers).
"""
import torch

__all__ = ["make_x56", "functionals_from_grad"]


def functionals_from_grad(gx, gy, area, eps):
    """(b, n) gradients of E at n quadrature points of equal weight -> J_tv, J_h1, J_ey, each (b,)."""
    g2 = gx ** 2 + gy ** 2
    return area * (torch.sqrt(g2 + eps ** 2) - eps).mean(dim=1), area * g2.mean(dim=1), area * (gy ** 2).mean(dim=1)


def make_x56(Base, lam_tv=0.0, tv_eps=0.01, lam_h1=0.0, lam_ey=0.0, nq=(24, 8), monitor=False):
    lam_tv, tv_eps, lam_h1, lam_ey = float(lam_tv), float(tv_eps), float(lam_h1), float(lam_ey)
    nqx, nqy = int(nq[0]), int(nq[1]); monitor = bool(monitor)
    if lam_tv < 0 or lam_h1 < 0 or lam_ey < 0:
        raise ValueError("x56: the weights must be >= 0")
    if not tv_eps > 0:
        raise ValueError("x56: tv_eps must be > 0")
    if nqx < 1 or nqy < 1:
        raise ValueError("x56: nq must be two integers >= 1")
    active = lam_tv > 0 or lam_h1 > 0 or lam_ey > 0

    class DICPlaneStressLossX56(Base):
        X56 = dict(lam_tv=lam_tv, tv_eps=tv_eps, lam_h1=lam_h1, lam_ey=lam_ey, nq=(nqx, nqy), monitor=monitor)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if active or monitor:
                w = float(self.W_hat)
                print(f"[x56 loss] {'active' if active else 'monitor only (nothing added to the loss)'}: lam_tv={lam_tv:g} (eps {tv_eps:g}) lam_h1={lam_h1:g} "
                      f"lam_ey={lam_ey:g}; {nqx} x {nqy} = {nqx * nqy} stratified random points per coupon and call; W_hat={w:.4f}; "
                      f"lam_ey {lam_ey:g} = x48's --x48_lamey {lam_ey * w / 100.0:.4g} with its 100 points", flush=True)

        def x56_points(self, b):
            dev, dt = self.sensor_xy.device, self.sensor_xy.dtype
            r = torch.rand(b, nqx, nqy, 2, device=dev, dtype=dt)
            x = (torch.arange(nqx, device=dev, dtype=dt).view(1, nqx, 1) + r[..., 0]) / nqx
            y = (torch.arange(nqy, device=dev, dtype=dt).view(1, 1, nqy) + r[..., 1]) / nqy * self.W_hat
            return torch.stack([x, y], dim=3).reshape(b, nqx * nqy, 2)

        def x56_functionals(self, vae, z, graph=True):
            """J_tv, J_h1, J_ey per coupon, each (b,) (uses only _decode_grad)."""
            b = z.shape[0]
            pts, _, _, e = self._decode_grad(vae, z, self.x56_points(b))
            g = torch.autograd.grad(e, pts, grad_outputs=torch.ones_like(e), create_graph=graph)[0].reshape(b, nqx * nqy, 2)
            return functionals_from_grad(g[..., 0], g[..., 1], float(self.W_hat), tv_eps)

        def x56_extra(self, vae, z):
            """The x56 term alone: (term or None, metrics)."""
            if not (active or monitor):
                return None, {}
            jtv, jh1, jey = self.x56_functionals(vae, z, graph=active)
            new = dict(J_tv=jtv.mean().item(), J_h1=jh1.mean().item(), J_ey=jey.mean().item())
            if not active:
                new["x56_pen"] = 0.0
                return None, new
            pen = (lam_tv * jtv + lam_h1 * jh1 + lam_ey * jey).mean()
            new["x56_pen"] = pen.item()
            return pen, new

        def residual(self, vae, z):
            total, metrics = super().residual(vae, z)
            extra, new = self.x56_extra(vae, z)
            metrics.update(new)
            if extra is not None:
                total = total + extra
                metrics["residual"] = total.item()
            return total, metrics

    DICPlaneStressLossX56.__name__ = "DICPlaneStressLossX56" if (active or monitor) else Base.__name__
    return DICPlaneStressLossX56
