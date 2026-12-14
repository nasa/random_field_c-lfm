"""Test-time 2-D elastic refinement of a trained modulus prediction on welded coupons."""
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from cohort import POINTS, X
from coupon_femu import NU, WIDTH, NoisePrecision, rigid_basis, strip
from dic_reference.mechanics import Load, TrialError
from elastic import ElasticModel


WELD_INTERVAL = (.30, .75)


def weld_basis(points):
    """Two parent levels and seven localized axial functions crossed with four width modes."""
    x, y = points.T
    left, right = WELD_INTERVAL
    t = np.clip((x - left) / (right - left), 0., 1.)
    blend = t**2 * (3. - 2. * t)
    knots = np.linspace(left, right, 9)
    h = knots[1] - knots[0]
    columns = [1. - blend, blend]
    scales = [.20, .20]
    for center in knots[1:-1]:
        distance = np.minimum(np.abs((x - center) / h), 1.)
        bump = .5 * (1. + np.cos(np.pi * distance))
        for mode in range(4):
            columns.append(bump * np.cos(mode * np.pi * y / WIDTH))
            scales.append(.10 / (1. + mode**2))
    return np.column_stack(columns), np.asarray(scales)


def full_strip():
    x = np.r_[np.linspace(-.4, 0., 10)[:-1], np.linspace(0., 1., 23)[:-1], np.linspace(1., 1.4, 10)]
    y = np.linspace(0., WIDTH, 11)
    mesh = strip(x, y)
    left = np.flatnonzero(mesh.xy[:, 0] == x[0])
    right = np.flatnonzero(mesh.xy[:, 0] == x[-1])
    fixed = np.r_[2 * left, 2 * left[0] + 1]
    force = np.zeros(2 * mesh.n)
    force[2 * right[:-1]] += np.diff(y) / 2.
    force[2 * right[1:]] += np.diff(y) / 2.
    return mesh, Load(fixed, np.zeros(len(fixed)), force)


class AlignedMeasurement:
    def __init__(self, mesh, values, mask, coefficients):
        self.mask = mask.ravel()
        self.N = sparse.kron(mesh.interpolate(POINTS[self.mask]), sparse.eye(2), format="csr")
        self.rigid = np.linalg.qr(rigid_basis(POINTS[self.mask]), mode="reduced")[0]
        self.measured = self.project(values[mask].ravel())
        self.precision = NoisePrecision(mask.shape, mask, coefficients, False)

    def project(self, v):
        return v - self.rigid @ (self.rigid.T @ v)

    def predict(self, v):
        return self.project(self.N @ v)

    def weight(self, v):
        # Handles a residual vector and a full sensitivity matrix with the same marginal covariance.
        weighted = np.empty_like(v)
        for i, (Q, cross, factor) in enumerate(self.precision.parts):
            values = v[i::2]
            w = Q @ values
            if cross is not None:
                w -= cross @ cho_solve(factor, cross.T @ values)
            weighted[i::2] = w
        return weighted


class WeldRefinement:
    def __init__(self):
        self.mesh, self.load = full_strip()
        self.model = ElasticModel(self.mesh, NU, self.load.fixed)
        self.basis, self.scales = weld_basis(self.mesh.xy)
        self.standard_basis = self.basis * self.scales
        self.sensor_basis = self.mesh.interpolate(POINTS) @ self.basis
        if np.linalg.matrix_rank(self.sensor_basis) != self.sensor_basis.shape[1]:
            raise ValueError("The sensor grid does not resolve the prescribed weld basis.")

    def fit(self, values, mask, coefficients, neural_field=None):
        obs = AlignedMeasurement(self.mesh, values, mask, coefficients)
        mean = np.zeros(self.basis.shape[1])
        if neural_field is not None:
            if not np.isfinite(neural_field).all() or (neural_field <= 0.).any():
                raise ValueError("The log-modulus refinement requires a positive finite neural prediction.")
            mean = np.linalg.lstsq(self.sensor_basis, np.log(neural_field.astype(float)).ravel(),
                                   rcond=None)[0]
        center = self.basis @ mean
        z = np.zeros(len(mean))

        def evaluate(z):
            state = self.model.solve(center + self.standard_basis @ z, self.load)
            residual = obs.predict(state.u) - obs.measured
            weighted = obs.weight(residual)
            value = .5 * (residual @ weighted + z @ z)
            return state, weighted, float(value)

        state, weighted, value = evaluate(z)
        initial_value = value
        status = "iteration limit"
        history = []
        for iteration in range(200):
            J = obs.predict(state.sensitivity(self.standard_basis))
            g = J.T @ weighted + z
            H = J.T @ obs.weight(J) + np.eye(len(z))
            delta = -cho_solve(cho_factor(H), g)
            decrement = -g @ delta
            history.append(dict(objective=value, gradient_inf=float(abs(g).max()),
                                newton_decrement=float(decrement)))
            if decrement <= 1e-10 * max(value, 1.):
                status = "converged"
                break
            for power in range(20):
                step = .5**power
                proposed = z + step * delta
                try:
                    new_state, new_weighted, new_value = evaluate(proposed)
                except TrialError:
                    continue
                if new_value <= value - 1e-4 * step * decrement:
                    z, state, weighted, value = proposed, new_state, new_weighted, new_value
                    break
            else:
                status = "line search stopped"
                break
        fitted = mean + self.scales * z
        field = np.exp(self.sensor_basis @ fitted).reshape(X.shape)
        return field, dict(status=status, iterations=len(history), initial_objective=initial_value,
                           objective=value, prior_coefficients=mean.tolist(), coefficients=fitted.tolist(),
                           history=history)
