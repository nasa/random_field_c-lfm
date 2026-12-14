"""Touminet-style empirical-Bayes FEMU on measured axial cuts at x=0 and x=1."""
import numpy as np

from cohort import POINTS, X, Y_AXIS
from coupon_femu import Conditional, INITIAL, NU, WIDTH, NoisePrecision, Observation, strip
from dic_reference.femu import Variogram
from dic_reference.mechanics import Load
from elastic import ElasticModel
from conditional_gn import ConditionalGaussNewton


class GaugeFEMU:
    def __init__(self, nx=22, ny=10):
        gx = np.linspace(0., 1., nx + 1)
        gy = np.linspace(0., WIDTH, ny + 1)
        self.mesh = strip(gx, gy)
        ends = np.r_[np.flatnonzero(self.mesh.xy[:, 0] == 0.), np.flatnonzero(self.mesh.xy[:, 0] == 1.)]
        self.fixed = (2 * ends[:, None] + np.arange(2)).ravel()
        self.model = ElasticModel(self.mesh, NU, self.fixed)
        self.trace_basis = np.stack([np.interp(Y_AXIS, gy, row) for row in np.eye(len(gy))], axis=1)
        self.sensor_basis = self.mesh.interpolate(POINTS)
        self.variogram = Variogram(self.mesh.xy, bins=16)
        self.interior = ((X > 0.) & (X < 1.)).ravel()

    def inputs(self, values, mask, coefficients, diagonal):
        traces = []
        for idx in (0, -1):
            keep = mask[idx]
            if np.linalg.matrix_rank(self.trace_basis[keep]) < self.trace_basis.shape[1]:
                raise ValueError("The measured end displacements underdetermine the boundary trace.")
            traces.append(np.linalg.lstsq(self.trace_basis[keep], values[idx, keep], rcond=None)[0])
        load = Load(self.fixed, np.concatenate(traces).ravel(), np.zeros(2 * self.mesh.n))
        W = NoisePrecision(mask[1:-1].shape, mask[1:-1], coefficients, diagonal)
        observation = Observation(self.mesh, POINTS, mask.ravel(), values.reshape(-1, 2), self.interior, W)
        return load, observation

    def fit(self, values, mask, coefficients, diagonal):
        load, obs = self.inputs(values, mask, coefficients, diagonal)
        m = np.zeros(self.mesh.n)
        prior = INITIAL
        history = []
        final_solve = False
        use_gn = False
        status = "outer iteration limit"
        for step in range(17):
            conditional = Conditional(self.model, load, obs, prior)
            if use_gn:
                m, info = ConditionalGaussNewton(conditional).fit(m)
            else:
                m, info = conditional.fit(m)
                if not info["success"]:
                    first_attempt = info
                    m, info = ConditionalGaussNewton(conditional).fit(m)
                    info["lbfgs_before_fallback"] = first_attempt
                    use_gn = True
            info.update(variance=prior.variance, length=prior.ell, smoothness=prior.nu,
                        log_E_sd=float(np.std(m)))
            history.append(info)
            if step == 0:
                fixed_field = np.exp(self.sensor_basis @ m).reshape(X.shape)
            if not info["success"]:
                status = "conditional optimizer stopped"
                break
            if final_solve:
                status = "converged"
                break
            if step == 16:
                break
            try:
                update, report = self.variogram.fit(m, prior)
            except (ValueError, RuntimeError) as exc:
                status = str(exc)
                break
            info["variogram_near_bounds"] = report["near_bounds"]
            change = max(abs(np.log(update.ell / prior.ell)), abs(np.log(update.variance / prior.variance)))
            info["log_change"] = float(change)
            final_solve = update.nu == prior.nu and change <= .05
            prior = update
        state = self.model.solve(m, load)
        force = state.section_force(WIDTH, [1., 0.])[0]
        if abs(force / WIDTH - 1.) > 1e-7:
            raise ArithmeticError("The exact gauge force constraint failed.")
        field = np.exp(self.sensor_basis @ m).reshape(X.shape)
        return field, fixed_field, dict(status=status, force=force, history=history)
