"""
noise_covariance_loss.py (2026-11-19). EXPLORATORY, NOT A GATE RESULT. NOT USED BY ANY TRAINER YET.

A data term for the 2D VAE that uses a full noise covariance instead of independent strain stencils:

    rec_k = 1/2 * r_k' Sigma_k^-1 r_k ,   r_k = decoded - measured displacement of coupon k at its valid sensors (ux and uy),
    Sigma_k = s_k^2 * Sigma0              (Sigma0: one normalized covariance for all coupons, s_k^2: the coupon's noise level)

Three things are exact, not approximated:
  * rigid motion: the value is the minimum over a shift in x, a shift in y and a rotation added to r (a least-squares gauge in the
    Sigma metric), so it does not depend on how either field's gauge was fixed;
  * missing sensors: Sigma is restricted to the coupon's valid sensors (the marginal Gaussian), not zero-filled;
  * strain form: with every sensor valid this number EQUALS (eps_dec - eps_obs)' (B Sigma B')^+ (eps_dec - eps_obs) for the trainer's
    three strain stencils B (2643 stencils from 1845 free displacement values: B Sigma B' is singular, hence the pseudo-inverse).
    The displacement form is used because it needs no pseudo-inverse and handles missing sensors. Tested in check_whiten_x50.py.

Sigma0 comes from fit_noise_covariance.py (fitted to the no-load traces), saved as whiten_x50.npz, and is rebuilt here by build_sigma() so
that the analysis and the loss use the same code. Model kinds:
  white     independent sensors, one variance per component
  stencil   what the current loss assumes: independent strain stencils (exx, eyy, gamma_xy) with variances s2
  kron      per component, Sigma_x (44 x 44) (x) Sigma_y (21 x 21)
  lowrank   diagonal D + U U'                (Woodbury backend available)
  matern    per component white + Matern-5/2, plus 11 named drift modes with a fitted covariance
  hybrid    the matern model plus U U' with free modes
Vector order everywhere in numpy: [ux at sensors i * ny + j, then uy], i along x (0..nx-1), j across the width.
Python 3.10 compatible. No new state in any trainer; nothing here runs unless called.

make_whitened(LossBase, npz, model) at the end returns the 2D loss class with its data term replaced by WhitenedDICLoss. It is written
from how the trainers CALL the data term (rec, rm = loss.rec_from_decoded(f, x, u); rm['rec_per_term'], rm['n_stencils']; u columns
0-1 measured displacement, 2 valid, 3-5 the coupon's strain-noise variances). The base method's source was not available when this was
written: check_whiten_x50.py C8 tests on the cluster that the 'stencil' model through this class reproduces the trainer's own data
term. No launcher uses make_whitened yet.
"""
import numpy as np
import torch
from torch import nn

NX, NY = 44, 21
ZONES = dict(A36=(0.05, 0.35), weld=(0.35, 0.74), L304=(0.74, 0.95))
__all__ = ["WhitenedDICLoss", "make_whitened", "build_sigma", "rigid_basis", "strain_ops", "drift_modes", "grid_xy", "matern52", "pack_model", "unpack_model"]


# ---------------------------------------------------------------------------------------------------------------- numpy helpers
def grid_xy(nx=NX, ny=NY):
    h = 1.0 / (nx - 1)
    X, Y = np.meshgrid(np.arange(nx) * h, np.arange(ny) * h, indexing="ij")
    return h, X.ravel(), Y.ravel()


def rigid_basis(nx=NX, ny=NY):
    """(2n, 3) orthonormal basis of ux = a + c y, uy = b - c x (v2's fix_gauge modes)."""
    _, xf, yf = grid_xy(nx, ny); n = nx * ny
    A = np.zeros((2 * n, 3)); A[:n, 0] = 1.0; A[n:, 1] = 1.0; A[:n, 2] = yf; A[n:, 2] = -xf
    return np.linalg.qr(A)[0]


def strain_ops(nx=NX, ny=NY):
    """The trainer's 2-point stencils as dense matrices on [ux, uy]: exx (nx-1, ny), eyy (nx, ny-1), gamma_xy (nx-1, ny-1; lower-left)."""
    h = 1.0 / (nx - 1); n = nx * ny; idx = np.arange(n).reshape(nx, ny)

    def op(rows, cols, vals, m):
        B = np.zeros((m, 2 * n)); np.add.at(B, (rows, cols), vals); return B
    a, b = idx[:-1, :].ravel(), idx[1:, :].ravel(); m = len(a); r = np.arange(m)
    Bxx = op(np.r_[r, r], np.r_[a, b], np.r_[-np.ones(m), np.ones(m)] / h, m)
    a, b = idx[:, :-1].ravel(), idx[:, 1:].ravel(); m = len(a); r = np.arange(m)
    Byy = op(np.r_[r, r], n + np.r_[a, b], np.r_[-np.ones(m), np.ones(m)] / h, m)
    c, cy, cx = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(); m = len(c); r = np.arange(m); o = np.ones(m) / h
    Bxy = op(np.r_[r, r, r, r], np.r_[cy, c, n + cx, n + c], np.r_[o, -o, o, -o], m)
    return Bxx, Byy, Bxy


def matern52(r):
    return (1.0 + np.sqrt(5.0) * r + 5.0 * r ** 2 / 3.0) * np.exp(-np.sqrt(5.0) * r)


def drift_modes(nx=NX, ny=NY, zones=(0.35, 0.74)):
    """Named smooth displacement modes (2n, m), not normalized, and their names. Strain meaning in brackets.
    The three rigid modes are not in the list; 'shear' is the symmetric partner of the rotation."""
    _, xf, yf = grid_xy(nx, ny); n = nx * ny; W = yf.max(); xc, yc = xf - xf.mean(), yf - yf.mean(); t = yc / (W / 2); z = np.zeros(n)
    hinge = lambda a: np.maximum(xf - a, 0.0) - np.maximum(xf - a, 0.0).mean()
    M = [("stretch_x [exx = 1]", np.r_[xc, z]), ("stretch_y [eyy = 1]", np.r_[z, yc]), ("shear [gxy = 1]", np.r_[yc / 2, xc / 2]),
         ("tilt_x [exx = t]", np.r_[xc * t, z]), ("grad_x [exx = x]", np.r_[xc ** 2 - (xc ** 2).mean(), z]), ("ux_yy [ux = t^2]", np.r_[t ** 2 - (t ** 2).mean(), z]),
         ("grad_y [eyy = t]", np.r_[z, (t ** 2 - (t ** 2).mean()) * W / 4]), ("tilt_y [eyy = x]", np.r_[z, xc * yc]), ("bend [uy = x^2]", np.r_[z, xc ** 2 - (xc ** 2).mean()]),
         ("zone_weld+304L [exx step at %.2f]" % zones[0], np.r_[hinge(zones[0]), z]), ("zone_304L [exx step at %.2f]" % zones[1], np.r_[hinge(zones[1]), z])]
    return np.stack([m for _, m in M], 1), [k for k, _ in M]


def _matern_block(sw, sm, lx, ly, nx, ny):
    _, xf, yf = grid_xy(nx, ny)
    r = np.sqrt(((xf[:, None] - xf[None, :]) / lx) ** 2 + ((yf[:, None] - yf[None, :]) / ly) ** 2)
    K = sm ** 2 * matern52(r); K[np.diag_indices_from(K)] += sw ** 2
    return K


def build_sigma(m):
    """Normalized covariance Sigma0 (2n, 2n) of one model (dict with 'kind' and its arrays; see fit_noise_covariance.py)."""
    kind = str(m["kind"]); nx, ny = int(m.get("nx", NX)), int(m.get("ny", NY)); n = nx * ny
    S = np.zeros((2 * n, 2 * n))
    if kind == "white":
        S[np.diag_indices(2 * n)] = np.repeat(np.asarray(m["var"], float), n)
    elif kind == "stencil":
        Q = rigid_basis(nx, ny); Lam = sum(B.T @ B / float(v) for B, v in zip(strain_ops(nx, ny), np.asarray(m["s2"], float)))
        eps = np.trace(Lam) / (2 * n) * 1e-6                       # rigid modes get a huge variance; no result depends on it
        S = np.linalg.inv(Lam + eps * Q @ Q.T)
    elif kind == "kron":
        S[:n, :n] = np.kron(m["A_ax"], m["B_ax"]); S[n:, n:] = np.kron(m["A_tr"], m["B_tr"])
    elif kind == "lowrank":
        U = np.asarray(m["U"], float).reshape(2 * n, -1); S = U @ U.T; S[np.diag_indices(2 * n)] += np.asarray(m["D"], float)
    elif kind in ("matern", "hybrid"):
        th = np.asarray(m["theta"], float)                          # (2, 4): sw, sm, lx, ly per component
        S[:n, :n] = _matern_block(*th[0], nx, ny); S[n:, n:] = _matern_block(*th[1], nx, ny)
        Phi = drift_modes(nx, ny, tuple(np.asarray(m["zones"], float)))[0]; S += Phi @ np.asarray(m["C"], float) @ Phi.T
        if kind == "hybrid":
            U = np.asarray(m["U"], float).reshape(2 * n, -1); S += U @ U.T
    else:
        raise ValueError(f"unknown model kind {kind}")
    return 0.5 * (S + S.T)


def pack_model(prefix, m):
    """dict of arrays for np.savez: one model under '<prefix>__<key>'."""
    return {f"{prefix}__{k}": np.asarray(v) for k, v in m.items()}


def unpack_model(npz, prefix):
    out = {k.split("__", 1)[1]: npz[k] for k in npz.files if k.startswith(prefix + "__")}
    if not out:
        raise KeyError(f"no model '{prefix}' in the file; it has: {sorted(set(k.split('__')[0] for k in npz.files if '__' in k))}")
    out["kind"] = str(out["kind"])
    return out


# ---------------------------------------------------------------------------------------------------------------- the loss
class WhitenedDICLoss(nn.Module):
    """
    forward(u_dec, u_obs, valid=None, scale2=None) -> (loss, info)
      u_dec, u_obs  (b, n, 2)  decoded and measured displacement at the sensors, sensor order i * ny + j (v2's order)
      valid         (b, n) bool or 0/1; None = every sensor valid. A sensor is used only if valid (both components).
      scale2        (b,) noise level s_k^2 of each coupon relative to the level Sigma0 was normalized to; None = 1.
      loss          1/2 * mean over coupons of r' Sigma_k^-1 r          (a sum over sensors per coupon, as the trainer's rec)
      info          chi2 (b,) = r' Sigma_k^-1 r, dof (b,) = 2 * valid sensors - 3, chi2_per_dof (scalar; 1.0 for pure noise)
    Backends: 'dense' (any Sigma0; one (2n, 2n) matrix-vector product per coupon) or 'lowrank' (Sigma0 = diag(D) + U U', Woodbury).
    All arithmetic in float64 whatever the model's precision; gradients flow to u_dec only. No trainable parameters.
    """

    def __init__(self, sigma0=None, D=None, U=None, nx=NX, ny=NY):
        super().__init__()
        self.nx, self.ny, self.n = int(nx), int(ny), int(nx) * int(ny)
        Q = torch.as_tensor(rigid_basis(nx, ny), dtype=torch.float64)
        self.register_buffer("Q", Q, persistent=False)
        if sigma0 is not None:
            if D is not None or U is not None:
                raise ValueError("give sigma0 OR (D, U)")
            S = torch.as_tensor(np.asarray(sigma0), dtype=torch.float64)
            if S.shape != (2 * self.n, 2 * self.n):
                raise ValueError(f"sigma0 must be {(2 * self.n, 2 * self.n)}, got {tuple(S.shape)}")
            Lam = torch.cholesky_inverse(torch.linalg.cholesky(S)); LQ = Lam @ Q
            P = Lam - LQ @ torch.linalg.solve(Q.T @ LQ, LQ.T)        # precision with the rigid modes profiled out
            self.register_buffer("prec", 0.5 * (P + P.T), persistent=False)
            self.backend = "dense"
        else:
            if D is None or U is None:
                raise ValueError("give sigma0 OR (D, U)")
            D = torch.as_tensor(np.asarray(D), dtype=torch.float64).reshape(-1); U = torch.as_tensor(np.asarray(U), dtype=torch.float64).reshape(2 * self.n, -1)
            if D.numel() != 2 * self.n or (D <= 0).any():
                raise ValueError("D must be 2n positive numbers")
            self.register_buffer("D", D, persistent=False); self.register_buffer("U", U, persistent=False)
            self.backend = "lowrank"

    @classmethod
    def from_npz(cls, path, model="hybrid", backend=None):
        z = np.load(path, allow_pickle=False); m = unpack_model(z, model); nx, ny = int(m.get("nx", NX)), int(m.get("ny", NY))
        if backend == "lowrank" or (backend is None and m["kind"] == "lowrank"):
            if m["kind"] != "lowrank":
                raise ValueError("the Woodbury backend needs a 'lowrank' model")
            return cls(D=m["D"], U=m["U"], nx=nx, ny=ny)
        return cls(sigma0=build_sigma(m), nx=nx, ny=ny)

    # ---- pieces
    def _flat(self, u_dec, u_obs, valid):
        b, n, _ = u_dec.shape
        if n != self.n:
            raise ValueError(f"{n} sensors, the covariance was built for {self.n}")
        r = (u_dec - u_obs).to(torch.float64).permute(0, 2, 1).reshape(b, 2 * n)
        if valid is None:
            return r, None
        w = (valid.reshape(b, n) > 0.5).to(torch.float64).repeat(1, 2)
        return r * w, (w if bool((w < 0.5).any()) else None)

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
        corr = (ym * torch.cholesky_solve(ym[:, :, None], torch.linalg.cholesky(A))[:, :, 0]).sum(1)
        return q.index_add(0, rows, -corr)

    def _chi2_lowrank(self, r, w):
        b = r.shape[0]; k = self.U.shape[1]
        Di = (1.0 / self.D)[None, :] if w is None else w / self.D[None, :]                                   # (1 or b, 2n)
        X = torch.cat([r[:, :, None], (self.Q[None] if w is None else self.Q[None] * w[:, :, None]).expand(b, -1, -1)], dim=2)   # (b, 2n, 4)
        UtDi = self.U.T[None] * Di[:, None, :]                                                               # (1 or b, k, 2n)
        C = torch.eye(k, dtype=torch.float64, device=r.device)[None] + UtDi @ self.U[None]                   # capacitance
        UX = UtDi @ X                                                                                        # (b, k, 4)
        S = X.transpose(1, 2) @ (Di[:, :, None] * X) - UX.transpose(1, 2) @ torch.cholesky_solve(UX, torch.linalg.cholesky(C).expand(b, k, k))
        a = S[:, 1:, 0:1]
        return S[:, 0, 0] - (a * torch.linalg.solve(S[:, 1:, 1:], a)).sum((1, 2))

    def forward(self, u_dec, u_obs, valid=None, scale2=None):
        r, w = self._flat(u_dec, u_obs, valid)
        chi2 = self._chi2_dense(r, w) if self.backend == "dense" else self._chi2_lowrank(r, w)
        if scale2 is not None:
            chi2 = chi2 / scale2.to(torch.float64).reshape(-1)
        if valid is None:
            dof = torch.full((r.shape[0],), 2.0 * self.n - 3.0, dtype=torch.float64, device=r.device)
        else:
            dof = 2.0 * (valid.reshape(r.shape[0], self.n) > 0.5).sum(1).to(torch.float64) - 3.0
        loss = 0.5 * chi2.mean()
        return loss.to(u_dec.dtype), dict(chi2=chi2.detach(), dof=dof, chi2_per_dof=float((chi2.detach() / dof).mean()))


# ---------------------------------------------------------------------------------------------------------------- trainer adapter
def make_whitened(Base, npz_path, model=None, s2_ratio=None):
    """Subclass of the 2D loss class Base whose rec_from_decoded is the whitened data term (see the module docstring: unverified
    against Base's own method until check_whiten_x50.py C8 has run). model: a name in the file (default: the file's 'best').
    The coupon's level: s_k^2 = (s2_xx + s2_yy) / 2 / (s2_ratio * level_median^2), s2 = the coupon's variances in u[:, :, 3:5] (mean over
    its valid sensors), level_median = the traces' median training level the covariance was normalized to, s2_ratio = how v2's variances
    relate to the trace levels (default: the file's measured median, 1 if it was not measured)."""
    z = np.load(npz_path, allow_pickle=False); name = str(model if model is not None else z["best"])
    ratio = float(s2_ratio) if s2_ratio is not None else (float(z["v2_s2_ratio"]) if "v2_s2_ratio" in z.files else 1.0)
    ref = ratio * float(z["level_median"]) ** 2

    class DICPlaneStressLossX50(Base):
        X50 = dict(npz=str(npz_path), model=name, s2_ratio=ratio, level_ref2=ref)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.x50 = WhitenedDICLoss.from_npz(npz_path, name)           # buffers are not written to checkpoints
            print(f"[x50 loss] whitened data term: model '{name}' from {npz_path}, backend {self.x50.backend}, level reference {ref:.6g}", flush=True)

        def rec_from_decoded(self, f, x, u):
            w = (u[..., 2] > 0.5).to(u.dtype); s2 = (0.5 * (u[..., 3] + u[..., 4]) * w).sum(1) / w.sum(1).clamp(min=1.0)
            loss, info = self.x50(f[..., :2], u[..., :2], valid=u[..., 2], scale2=s2 / ref)
            dof = float(info["dof"].mean())
            return loss, {"rec_per_term": float(loss.detach()) / dof, "n_stencils": dof, "chi2_per_dof": info["chi2_per_dof"]}

    return DICPlaneStressLossX50
