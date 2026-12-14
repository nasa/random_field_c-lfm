"""
whitened_data_term.py (2026-11-19). EXPLORATORY, NOT A GATE RESULT.
The 2D data term with the fitted noise covariance in place of independent strain stencils. Default model 'matern': per component white +
Matern-5/2, plus 11 named drift modes with a fitted covariance (74 numbers, fitted on the training coupons' no-load traces by
data_prep/fit_noise_covariance.py; findings_x50_noisecov_1119.md). Used through scripts/dic_2d/train_dic_2d_x53.py. No existing file is edited.

  make_x53(LossBase, npz, model='matern'): subclass whose rec_from_decoded returns
      rec = 1/2 x mean over coupons of r' Sigma_k^-1 r ,   r = decoded - measured displacement at the coupon's valid sensors (ux and uy)
      Sigma_k = s_k^2 Sigma0 ,   s_k^2 = (n_xx s2_xx + n_yy s2_yy) / (n_xx + n_yy) / level_median^2
  (clfm/problems/noise_covariance_loss.WhitenedDICLoss: pure quadratic; exact for rigid motion and missing sensors; here with its small
   missing-sensor solve on the CPU, so that the job needs no linear-algebra routine on the GPU.)
  s2_xx, s2_yy = the coupon's noise variances in the data folder (u columns 3, 4), n_xx, n_yy = the numbers of exx and eyy stencils, so
  s_k^2 is the coupon's level as fit_noise_covariance.py defines it. THE FOLDER'S VARIANCES MUST COME FROM THE COUPON'S OWN NO-LOAD TRACES (a
  folder written by data_prep/set_noise_levels_test_problem.py), not from v2's columns, which are 0.51 / 1.42 / 1.63 x the trace level^2 (10 / 50 /
  90 % of coupons). The launcher refuses a folder without set_noise_levels_test_problem's marker. level_median = the level the covariance was normalized
  to (stored in the npz).

Metrics. rec_per_term, n_stencils, rec_xx, rec_yy, rec_xy keep the parent's meaning: the STENCIL misfit of the same decoded field with
the folder's variances, evaluated without gradient (it is not in the loss). The epoch log, the validation line (val_rpt_med) and the stop
checkpoint therefore use the same yardstick in a stencil run and a whitened run on the same folder. New: rec_white_per_dof (= rec / dof;
0.5 when the residual is pure noise), chi2_per_dof (1.0 for pure noise), dof (2 x valid sensors - 3, batch mean).
Nothing is added to checkpoints (the covariance buffers are not persistent). Python 3.10 compatible.
"""
import numpy as np
import torch

from clfm.problems.noise_covariance_loss import WhitenedDICLoss

__all__ = ["make_x53", "WhitenedCPUSolve"]


class WhitenedCPUSolve(WhitenedDICLoss):
    """WhitenedDICLoss (dense backend) whose missing-sensor correction, one small solve per coupon with missing sensors (as many unknowns
    as missing values), runs on the CPU: the training job then needs no linear-algebra routine on the GPU, only products and sums.
    Same numbers as the parent (check_x53.py K2 runs this class against the exact numpy likelihood on traces with missing sensors)."""

    def _chi2_dense(self, r, w):
        y = r @ self.prec; q = (y * r).sum(1)
        if w is None:
            return q
        miss = w < 0.5; cnt = miss.sum(1); rows = torch.nonzero(cnt > 0).flatten()
        if rows.numel() == 0:
            return q
        mmax = int(cnt.max()); k = rows.numel()
        order = torch.argsort(miss[rows].to(torch.int8), dim=1, descending=True)[:, :mmax]                   # missing indices first
        pad = torch.arange(mmax, device=r.device)[None, :] >= cnt[rows][:, None]                             # (k, mmax) padding
        A = self.prec[order[:, :, None], order[:, None, :]]
        eye = torch.eye(mmax, dtype=torch.float64, device=r.device).expand(k, mmax, mmax)
        A = torch.where(pad[:, :, None] | pad[:, None, :], eye, A)
        ym = torch.where(pad, torch.zeros((), dtype=torch.float64, device=r.device), torch.gather(y[rows], 1, order))
        sol = torch.cholesky_solve(ym.cpu()[:, :, None], torch.linalg.cholesky(A.detach().cpu()))[:, :, 0].to(r.device)
        return q.index_add(0, rows, -(ym * sol).sum(1))


def make_x53(Base, npz_path, model="matern"):
    z = np.load(npz_path, allow_pickle=False); name = str(model); ref = float(z["level_median"]) ** 2
    if not ref > 0:
        raise ValueError("x53: the covariance file has no level_median")

    class DICPlaneStressLossX53(Base):
        X53 = dict(npz=str(npz_path), model=name, level_ref2=ref)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.x53 = WhitenedCPUSolve.from_npz(npz_path, name, backend="dense")
            if (self.x53.nx, self.x53.ny) != (int(self.nx), int(self.ny)):
                raise ValueError(f"x53: the covariance is for a {self.x53.nx} x {self.x53.ny} grid, the loss for {self.nx} x {self.ny}")
            self.x53_n = (float((self.nx - 1) * self.ny), float(self.nx * (self.ny - 1)))
            print(f"[x53 loss] whitened data term: model '{name}' from {npz_path}; level reference {ref ** 0.5:.5f} (slope units); the coupon's "
                  f"level is read from the data folder's variances (they must come from the no-load traces)", flush=True)

        def rec_from_decoded(self, f_dec, x, u_true):
            with torch.no_grad():                                        # the stencil misfit of the same field, for the logs only
                _, pm = super().rec_from_decoded(f_dec.detach(), x, u_true)
            cu, cv, cm = getattr(self, "CH_UX", 0), getattr(self, "CH_UY", 1), getattr(self, "CH_MASK", 2)
            s2 = u_true[:, 0, getattr(self, "CH_S2", slice(3, 6))]       # (b, 3) per coupon
            nxx, nyy = self.x53_n
            scale2 = (nxx * s2[:, 0] + nyy * s2[:, 1]) / (nxx + nyy) / ref
            u_obs = torch.stack([u_true[:, :, cu], u_true[:, :, cv]], dim=2)
            rec, info = self.x53(f_dec[:, :, :2], u_obs, valid=u_true[:, :, cm], scale2=scale2)
            dof = float(info["dof"].mean())
            m = dict(pm)
            m.update(rec_white_per_dof=float(rec.detach()) / dof, chi2_per_dof=info["chi2_per_dof"], dof=dof)
            return rec, m

    return DICPlaneStressLossX53
