"""
clfm/problems/noise_floor.py (2026-11-17). NOISE FLOOR on the 2D data term (discrepancy principle; the 2D counterpart of
the 1D noise_sweep1d_x33d.py --floor_mode global --floor_kind hinge): no model should fit the noisy training data better than the true field
does, and the true field's misfit is the noise itself.

The data term of the trainers is rec = 0.5 * mean over coupons of sum_c sum_valid stencils (D_c (u_dec - data))^2 / s2_c (c = xx, yy, xy;
D_c the project's strain operator). The floor is what the TRUE field would score, in expectation:
    b_k = 0.5 * sum_c n_kc * M_c / s2_kc,   b = tau * mean over the batch of b_k
with n_kc the coupon's valid stencils of component c, s2_kc its noise weights, and M_c the mean square strain per stencil of the
CHARACTERIZED noise: the real no-load 2D traces of the TRAINING split (results/noise2d_x38_1116_1723/real_noise2d_x38.npz, 257 traces;
not the realizations in the training data; held-out traces not used). The training step uses max(rec, b) (hinge: no reward for fitting
below the floor; there only the KL and physics terms act). Global, not per coupon: per coupon the realized noise varies about 2x around the
pool mean (x40 data: the truth scores a median 0.33 and a mean 0.46 per term on the training coupons, the pool mean gives 0.46), so a
per-coupon floor at the pool mean would stop most coupons above the truth's own misfit.
Only the training step's data term is floored (reconstruction()); rec_from_decoded() (reports, evaluate(), validation) is unchanged.
Logged: data_floor (b), data_floored (1 when the hinge is active), rec_raw.
"""
import numpy as np
import torch

from clfm.problems.plane_stress_loss import stencil_valid


def pool_mean_square(npz_path):
    """M_c (3,) = mean over the training-split traces of the mean square strain per valid stencil (xx, yy, xy)."""
    Z = np.load(npz_path, allow_pickle=False)
    tr = Z["tr"].astype(np.float64); sp = Z["split"]; h = float(Z["h"])
    sel = np.array([str(s) == "train" for s in sp])
    if sel.sum() < 50:
        raise SystemExit(f"STOP: only {int(sel.sum())} training traces in {npz_path}")
    M = []
    for t in tr[sel]:
        v = ~np.isnan(t[..., 0]) & ~np.isnan(t[..., 1]); dx = np.nan_to_num(t[..., 0]); dy = np.nan_to_num(t[..., 1])
        exx = (dx[1:] - dx[:-1]) / h; eyy = (dy[:, 1:] - dy[:, :-1]) / h; gxy = (dx[:-1, 1:] - dx[:-1, :-1]) / h + (dy[1:, :-1] - dy[:-1, :-1]) / h
        vxx = v[1:] & v[:-1]; vyy = v[:, 1:] & v[:, :-1]; vxy = v[:-1, 1:] & v[:-1, :-1] & v[1:, :-1]
        M.append([(exx ** 2 * vxx).sum() / vxx.sum(), (eyy ** 2 * vyy).sum() / vyy.sum(), (gxy ** 2 * vxy).sum() / vxy.sum()])
    return np.array(M).mean(0), int(sel.sum())


def make_floored(Base, M, tau=1.0):
    """Subclass of the loss class Base with the hinge floor on the training data term."""
    Mt = torch.tensor(np.asarray(M, dtype=np.float64), dtype=torch.float32)

    class FlooredLoss(Base):
        FLOOR_M = Mt
        FLOOR_TAU = float(tau)

        def floor_b(self, u_true):
            """b_k per coupon (b,) for data u_true (b, n, 6)."""
            b = u_true.shape[0]
            mask = u_true[:, :, self.CH_MASK].reshape(b, self.nx, self.ny) > 0.5
            s2 = u_true[:, 0, self.CH_S2]
            vxx, vyy, vxy = stencil_valid(mask)
            n = torch.stack([vxx.sum(dim=(1, 2)), vyy.sum(dim=(1, 2)), vxy.sum(dim=(1, 2))], dim=1).to(s2.dtype)
            return 0.5 * (n * self.FLOOR_M.to(s2.device, s2.dtype) / s2).sum(1)

        def reconstruction(self, vae, z, x, u_true):
            rec, m = super().reconstruction(vae, z, x, u_true)
            fl = self.FLOOR_TAU * self.floor_b(u_true).mean()
            m = dict(m, data_floor=float(fl), data_floored=float(rec.detach() < fl), rec_raw=float(rec.detach()))
            return torch.maximum(rec, fl.detach()), m

    FlooredLoss.__name__ = f"Floored{Base.__name__}"
    return FlooredLoss
