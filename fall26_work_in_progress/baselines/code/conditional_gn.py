"""Dense reduced Gauss–Newton fallback for an ill-conditioned conditional gauge FEMU fit."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from coupon_femu import WIDTH
from dic_reference.mechanics import TrialError


class ConditionalGaussNewton:
    def __init__(self, conditional):
        self.c = conditional
        coords, r = conditional.coords, conditional.r
        v = r / np.linalg.norm(r)
        v[0] += 1. if v[0] >= 0. else -1.
        v /= np.linalg.norm(v)
        self.Z = np.eye(len(v))[:, 1:] - 2. * np.outer(v, v[1:])
        self.B = self.Z / coords.root[:, None]
        for _ in range(coords.alpha // 2):
            self.B = coords.factor.solve(coords.lump[:, None] * self.B)
        self.keep = np.repeat(conditional.obs.select, 2)

    def core(self, v):
        coords = self.c.coords
        if coords.alpha % 2 == 0:
            return v
        root = np.sqrt(coords.lump)
        if v.ndim == 2:
            root = root[:, None]
        return (coords.S @ (v / root)) / root

    def observe(self, v):
        obs = self.c.obs
        all_values = obs.N @ v
        return (all_values - obs.R @ (obs.R.T @ all_values))[self.keep]

    def weight(self, v):
        out = np.empty_like(v)
        for j, (Q, cross, factor) in enumerate(self.c.obs.weighting.parts):
            x = v[j::2]
            y = Q @ x
            if cross is not None:
                y -= cross @ cho_solve(factor, cross.T @ x)
            out[j::2] = y
        return out

    def evaluate(self, p, derivatives):
        c = self.c
        raw = self.B @ p
        state = c.model.solve(raw, c.load)
        force, fu, fm = state.section_force(WIDTH, [1., 0.])
        if not np.isfinite(force) or force <= 0.:
            raise TrialError("Nonpositive tensile force.")
        shift = np.log(WIDTH / force)
        z = self.Z @ p + shift * c.r
        residual = self.observe(state.u) - c.obs.measured.ravel()
        wr = self.weight(residual)
        qz = self.core(z)
        kin = .5 * (residual @ wr)
        reg = .5 * (z @ qz)
        fields = (float(kin + reg), raw + shift, float(kin), float(reg))
        if not derivatives:
            return fields
        du = state.sensitivity(self.B)
        dshift = -(fm @ self.B + fu @ du) / force
        prior_J = self.Z + np.outer(c.r, dshift)
        J = self.observe(du)
        g = J.T @ wr + prior_J.T @ qz
        H = J.T @ self.weight(J) + prior_J.T @ self.core(prior_J)
        return fields, g, .5 * (H + H.T)

    def fit(self, initial, maxiter=90):
        p = self.Z.T @ self.c.coords.from_field(initial)
        rejected = 0
        success = False
        reason = "Gauss–Newton iteration limit"
        for it in range(maxiter):
            fields, g, H = self.evaluate(p, True)
            total = fields[0]
            try:
                delta = -cho_solve(cho_factor(H), g)
            except np.linalg.LinAlgError:
                # A vanishing trust-region term handles floating-point loss of rank.
                delta = -cho_solve(cho_factor(H + np.eye(len(g)) * max(1., np.max(H.diagonal())) * 1e-10), g)
            slope = g @ delta
            if -slope <= 1e-10 * max(1., total):
                success, reason = True, "Gauss–Newton decrement"
                break
            for backtrack in range(36):
                step = .5**backtrack
                trial = p + step * delta
                try:
                    trial_value = self.evaluate(trial, False)[0]
                except TrialError:
                    trial_value = np.inf
                if trial_value <= total + 1e-4 * step * slope:
                    p = trial
                    break
                rejected += 1
            else:
                reason = "Gauss–Newton line search stopped"
                break
        fields, g, _ = self.evaluate(p, True)
        total, m, kin, reg = fields
        return m, dict(success=success, iterations=it+1, message=reason, objective=total,
                       kinematic=kin, prior_cost=reg, transformed_grad_inf=float(np.max(abs(g))),
                       rejected_trials=rejected, solver="Gauss–Newton")
