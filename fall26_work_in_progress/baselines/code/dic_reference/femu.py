"""Touminet et al., conditional MAP and the variogram empirical-Bayes iteration."""
from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar
from scipy.sparse.linalg import LinearOperator, splu
from scipy.spatial.distance import pdist
from scipy.special import gammaln, kve

from .mechanics import TrialError


@dataclass(frozen=True)
class Matern:
    variance: float     # log-field sill, i.e. sigma squared
    ell: float          # kernel argument r / ell, in mesh units
    nu: float

    @property
    def range(self):
        return self.ell * np.sqrt(8 * self.nu)


def prior_parts(mesh, prior):
    d = mesh.xy.shape[1]
    order = prior.nu + d / 2
    if min(prior.variance, prior.ell, prior.nu) <= 0 or not np.isclose(order, round(order)):
        raise ValueError("Positive parameters and integer alpha required.")
    order = int(round(order))
    S = mesh.mass + prior.ell**2 * mesh.stiff
    lumped = np.asarray(mesh.mass.sum(axis=1)).ravel()
    beta = np.exp(gammaln(prior.nu) - gammaln(order)) / (2**d * np.pi**(d / 2))
    return S, lumped, order, beta / (prior.variance * prior.ell**d)


def precision(mesh, prior):
    """Finite-domain natural boundary approximation, target normalization applied once."""
    S, mass_diag, alpha, scale = prior_parts(mesh, prior)
    def apply(x):
        y = S @ x
        divisor = mass_diag if y.ndim == 1 else mass_diag[:, None]
        for _ in range(alpha - 1):
            y = S @ (y / divisor)
        return scale * y
    return LinearOperator(S.shape, matvec=apply, rmatvec=apply, matmat=apply, dtype=float)


class PriorCoordinates:
    """Sparse invertible change of variables for an ill-conditioned fixed-prior solve."""
    def __init__(self, mesh, prior):
        self.S, self.lump, self.alpha, self.scale = prior_parts(mesh, prior)
        self.factor = splu(self.S.tocsc())
        self.root = np.sqrt(self.scale * self.lump)

    def to_field(self, z):
        x = z / self.root
        for _ in range(self.alpha // 2):
            x = self.factor.solve(self.lump * x)
        return x

    def from_field(self, x):
        for _ in range(self.alpha // 2):
            x = (self.S @ x) / self.lump
        return self.root * x

    def transpose(self, g):
        for _ in range(self.alpha // 2):
            g = self.lump * self.factor.solve(g, trans="T")
        return g / self.root

    def core(self, z):
        if self.alpha % 2 == 0:
            return z
        root_mass = np.sqrt(self.lump)
        return (self.S @ (z / root_mass)) / root_mass


def correlation(r, ell, nu):
    r = np.asarray(r, float)
    z = r / ell
    out = np.ones_like(z)
    use = z > 0
    x = z[use]
    log_corr = ((1 - nu) * np.log(2) - gammaln(nu) + nu * np.log(x) +
                np.log(kve(nu, x)) - x)
    out[use] = np.exp(np.minimum(log_corr, 0))
    return out


class Variogram:
    """Precompute a reproducible sample of node pairs and bin memberships."""
    def __init__(self, xy, bins=16, max_lag=None, max_nodes=1200, seed=1701):
        if bins < 6 or max_nodes < 5:
            raise ValueError("At least six bins and five nodes required.")
        rng = np.random.default_rng(seed)
        self.nodes = np.sort(rng.choice(len(xy), min(max_nodes, len(xy)), replace=False))
        x = np.asarray(xy)[self.nodes]
        self.dimension = x.shape[1]
        distances = pdist(x)
        if max_lag is None:
            max_lag = np.linalg.norm(np.ptp(x, axis=0)) / 2
        self.edges = np.linspace(0, max_lag, bins + 1)
        labels = np.searchsorted(self.edges, distances, side="right") - 1
        self.use = (distances > 0) & (labels >= 0) & (labels < bins)
        self.groups = labels[self.use]
        count = np.bincount(self.groups, minlength=bins)
        self.keep = count > 0
        self.count = count[self.keep]
        if len(self.count) < 5:
            raise ValueError("Too few populated variogram bins. Adjust bins or mesh.")
        self.r = np.bincount(self.groups, weights=distances[self.use], minlength=bins)[self.keep] / self.count

    def fit(self, field, guess, nu_limits=(0.25, 4.0)):
        z = np.asarray(field)[self.nodes].reshape(len(self.nodes), -1)
        variance = np.var(z, axis=0).mean()
        if variance <= np.finfo(float).eps * max(1., np.mean(z)**2):
            raise ValueError("Constant field. Its spatial correlation range is unidentified.")
        pairs = 0.5 * pdist(z, metric="sqeuclidean")[self.use] / z.shape[1]
        total = np.bincount(self.groups, weights=pairs, minlength=len(self.keep))
        empirical = total[self.keep] / self.count
        unit = max(empirical.max(), variance)
        lo = np.array([np.log(unit * 1e-4), np.log(self.r.min() / 10), np.log(nu_limits[0]), 0.0])
        hi = np.array([np.log(unit * 20), np.log(self.r.max() * 10), np.log(nu_limits[1]), 0.999])
        def model(v):
            sill, ell, nu = np.exp(v[:3])
            return sill * (1 - (1 - v[3]) * correlation(self.r, ell, nu))
        def residual(v):
            fitted = model(v)
            return np.sqrt(self.count) * (empirical - fitted) / np.maximum(fitted, unit * 1e-14)
        candidates = []
        for smoothness in (guess.nu, 0.5, 1.5, 3.5):
            start = [np.log(variance), np.log(guess.ell), np.log(smoothness), 0.03]
            fit = least_squares(residual, np.clip(start, lo + 1e-8, hi - 1e-8),
                                bounds=(lo, hi), max_nfev=700)
            if fit.success and np.isfinite(fit.cost):
                candidates.append(fit)
        if not candidates:
            raise RuntimeError("All variogram fits failed.")
        best = min(candidates, key=lambda f: f.cost)
        sill, ell, nu = np.exp(best.x[:3])
        half_d = self.dimension / 2
        alpha = max(int(np.floor(half_d)) + 1, int(np.floor(nu + half_d + .5)))
        discrete_nu = alpha - half_d
        prior = Matern(float(sill), float(ell * np.sqrt(nu / discrete_nu)), discrete_nu)
        info = dict(sill=float(sill), raw_ell=float(ell), raw_nu=float(nu),
                    nugget=float(sill * best.x[3]), rho=prior.range, bins=self.r.tolist(),
                    pairs=self.count.tolist(), independent_fields=z.shape[1], empirical=empirical.tolist(), fit=model(best.x).tolist(),
                    near_bounds=[bool(x) for x in ((best.x - lo < 1e-4) | (hi - best.x < 1e-4))])
        return prior, info



class GaussianHyperfit:
    """Profile the normalized FE Gaussian density over common variance and length (Eqs. 40–44)."""
    def __init__(self, mesh, mean, variance_prior=None, ell_bounds=None):
        self.mesh, self.mean, self.variance_prior = mesh, mean, variance_prior
        if variance_prior is not None:
            median, log_sd = variance_prior
            if not np.isfinite(variance_prior).all() or median <= 0 or log_sd < 0:
                raise ValueError("The hybrid variance prior requires a positive median and nonnegative log SD.")
        if ell_bounds is None:
            x = mesh.xy[mesh.cells]
            edges = [np.linalg.norm(x[:,a] - x[:,b], axis=1).min()
                     for a in range(x.shape[1]) for b in range(a)]
            ell_bounds = min(edges)/10, 10*np.linalg.norm(np.ptp(mesh.xy, axis=0))
        lo, hi = ell_bounds
        if not np.isfinite(ell_bounds).all() or not 0 < lo < hi:
            raise ValueError("Length bounds must be finite, positive and increasing.")
        self.interval = np.log([lo, hi])

    def profile(self, centered, ell, nu):
        # Center each component about its *specified* mean. No extra estimated intercept.
        S, D, alpha, scale = prior_parts(self.mesh, Matern(1., ell, nu))
        n, k = centered.shape
        logdet = n*np.log(scale) + alpha*np.log(np.abs(splu(S.tocsc()).U.diagonal())).sum()
        logdet -= (alpha - 1)*np.log(D).sum()
        y = centered
        for _ in range(alpha // 2):
            y = (S @ y)/D[:,None]
        energy = scale*(np.sum(D[:,None]*y*y) if alpha % 2 == 0 else np.sum(y*(S @ y)))
        if not np.isfinite(energy) or energy < 0:
            raise ValueError("The Gaussian field energy must be finite and nonnegative.")
        if energy == 0 and self.variance_prior is None:
            raise ValueError("Exact mean field. The free ML variance collapses to zero.")
        dofs = n*k
        log_ml = np.log(energy/dofs) if energy else -np.inf
        log_v, penalty = log_ml, 0.
        if self.variance_prior is not None:
            median, sd = self.variance_prior
            center = np.log(median)
            if sd == 0:
                log_v = center
            elif energy == 0:
                log_v = center - .5*dofs*sd**2
            elif abs(center - log_ml) > 1e-14:
                def score(s):
                    return .5*(dofs - energy*np.exp(-s)) + (s-center)/sd**2
                log_v = brentq(score, min(center, log_ml), max(center, log_ml))
            if sd > 0:
                penalty = .5*((log_v-center)/sd)**2
        if log_v < np.log(np.finfo(float).tiny):
            raise ValueError("The fitted variance is below the supported floating-point range.")
        value = .5*(energy / np.exp(log_v) + dofs*log_v - k*logdet) + penalty
        diagnostics = dict(field_energy_at_unit_variance=float(energy), logdet_precision=float(logdet-n*log_v),
                           log_variance_penalty=float(penalty), objective=float(value))
        return float(value), float(np.exp(log_v)), diagnostics

    def fit(self, field, guess, nu_limits=None):
        del nu_limits  # Likelihood and hybrid updates keep smoothness fixed.
        n = self.mesh.n
        data = np.asarray(field).reshape(n,-1)
        mean = np.asarray(self.mean)
        if mean.size == data.size:
            mean = mean.reshape(data.shape)
        elif mean.shape == (n,):
            mean = mean[:,None]
        centered = data - np.broadcast_to(mean,data.shape)
        def objective(log_ell):
            return self.profile(centered, np.exp(log_ell), guess.nu)[0]
        grid = np.linspace(*self.interval, 17)
        values = [objective(t) for t in grid]
        candidates = list(zip(values, grid))
        for i in range(1, len(grid)-1):
            if values[i] <= min(values[i-1], values[i+1]):
                opt = minimize_scalar(objective, bounds=(grid[i-1], grid[i+1]), method="bounded",
                                      options={"xatol":1e-8})
                candidates.append((opt.fun, opt.x))
        _, t = min(candidates)
        ell = float(np.exp(t))
        _, variance, report = self.profile(centered, ell, guess.nu)
        report.update(ell_bounds=np.exp(self.interval).tolist(), length_bound=bool(np.min(abs(self.interval-t)) < 1e-6),
                      independent_fields=centered.shape[1], variance_prior=self.variance_prior)
        return Matern(variance, ell, guess.nu), report


def component_action(action, vector, nodes):
    """Apply one nodal operator independently to interleaved scalar fields."""
    vector = np.asarray(vector)
    if vector.size == nodes:
        return action(vector.ravel())
    columns = vector.reshape(nodes,-1)
    return np.column_stack([action(column) for column in columns.T]).ravel()


@dataclass
class Measurements:
    H: object             # vector interpolation, or selected/scalar component observation operator
    observed: np.ndarray  # flat, interleaved vector
    Wu: object            # inverse covariance, dense/sparse matrix or LinearOperator
    force: float
    force_sd: float
    section_area: float
    direction: np.ndarray


    def kinematic(self, u):
        diff = self.H @ u - self.observed
        weighted = self.Wu @ diff
        return 0.5 * (diff @ weighted), self.H.T @ weighted


@dataclass
class ImageMeasurements:
    """Touminet Appendix A. One observation per valid pixel, equal residual variance."""
    pair: object
    residual_variance: float
    force: float
    force_sd: float
    section_area: float
    direction: np.ndarray

    def kinematic(self, u):
        if self.residual_variance <= 0:
            raise ValueError("Positive gray-level residual variance required.")
        r, D = self.pair.evaluate(u)
        weighted = r / self.residual_variance
        return 0.5 * (r @ weighted), D.T @ weighted


def data_cost_gradient(m, model, load, data):
    state = model.solve(m, load)
    force, Fu, Fm = state.section_force(data.section_area, data.direction)
    kinematic, gu = data.kinematic(state.u)
    if data.force_sd <= 0:
        raise ValueError("Use a strictly positive force standard deviation.")
    force_gap = force - data.force
    b = force_gap / data.force_sd**2
    value = kinematic + 0.5 * b * force_gap
    adj = state.inverse_tangent(gu + b * Fu, transpose=True)
    return value, b * Fm - state.parameter_transpose(adj)


def cost_gradient(m, model, load, data, mean, Q):
    value, grad = data_cost_gradient(m, model, load, data)
    q = Q @ (m - mean)
    return value + 0.5 * ((m - mean) @ q), grad + q


def fit_femu(model, load, data, mean, initial, prior, *, empirical=True, bins=16,
             outer_max=10, outer_tol=0.05, inner_max=700, ftol=1e-12, gtol=1e-6,
             max_lag=None, nu_limits=(0.25, 4.0), relaxation=1.0,
             hyper_method="variogram", variance_prior=None, ell_bounds=None, inner_memory=10):
    if inner_max < 1 or inner_memory < 1:
        raise ValueError("The L-BFGS iteration limit and history length must be positive.")
    if outer_max < 1 or outer_tol <= 0 or not 0 < relaxation <= 1:
        raise ValueError("Positive outer limit, positive tolerance, and 0 < relaxation <= 1 required.")
    m = np.array(initial, dtype=float, copy=True)
    mean = np.broadcast_to(mean, m.shape).ravel()
    n = model.mesh.n
    m = m.ravel()
    if hyper_method not in ("variogram", "ml", "hybrid"):
        raise ValueError("Unknown hyperparameter update.")
    if empirical and (hyper_method == "hybrid") != (variance_prior is not None):
        raise ValueError("A hybrid update requires --variance-prior MEDIAN LOG_SD; use it only with hybrid.")
    if hyper_method == "variogram" and ell_bounds is not None:
        raise ValueError("Explicit length bounds apply to ML or hybrid updates.")
    estimator = None
    if empirical:
        estimator = (Variogram(model.mesh.xy, bins, max_lag) if hyper_method == "variogram" else
                     GaussianHyperfit(model.mesh, mean, variance_prior, ell_bounds))

    history = []

    def minimize_field(evaluate, start):
        base = evaluate(start)
        penalty = 1e6 * max(1., abs(base[0]))
        rejected = 0
        def guarded(trial):
            nonlocal rejected
            if np.array_equal(start, trial):
                return base
            try:
                return evaluate(trial)
            except TrialError:
                rejected += 1
                diff = trial - start
                return base[0] + penalty * (1 + 0.5 * (diff @ diff)), penalty * diff
        opt = minimize(guarded, start, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=inner_max, gtol=gtol, ftol=ftol, maxls=40, maxcor=inner_memory))
        return opt, rejected

    def solve_given(start, hyper):
        scalar_Q = precision(model.mesh, hyper)
        Q = scalar_Q if m.size == n else LinearOperator((m.size,m.size), dtype=float,
                    matvec=lambda x: component_action(scalar_Q.matvec, x, n))
        def physical(x):
            return cost_gradient(x, model, load, data, mean, Q)
        result, rejected = minimize_field(physical, start)
        field = result.x
        iterations = result.nit
        first_stop = str(result.message)
        used_coordinates = not result.success
        if used_coordinates:
            # Repeated powers of S may make Euclidean L-BFGS stall. Keep the same objective.
            coords = PriorCoordinates(model.mesh, hyper)
            def mapped(action, vector):
                return component_action(action, vector, n)
            def transformed(z):
                value, grad = data_cost_gradient(mean + mapped(coords.to_field, z), model, load, data)
                q = mapped(coords.core, z)
                return value + 0.5 * (z @ q), mapped(coords.transpose, grad) + q
            result, extra = minimize_field(transformed, mapped(coords.from_field, field - mean))
            iterations += result.nit
            rejected += extra
            field = mean + mapped(coords.to_field, result.x)
        checked_value, checked_gradient = physical(field)
        record = dict(prior=asdict(hyper), cost=float(checked_value), iterations=int(iterations),
                      memory=inner_memory,
                      inadmissible_trials=rejected, first_stop=first_stop, prior_coordinate_retry=used_coordinates,
                      success=bool(result.success), message=str(result.message),
                      grad_inf=float(np.linalg.norm(checked_gradient, ord=np.inf)))
        history.append(record)
        return field, record

    for _ in range(outer_max):
        m, record = solve_given(m, prior)
        if not record["success"]:
            return m, prior, history, "inner solve failed"
        if not empirical:
            return m, prior, history, "conditional MAP converged"
        try:
            updated, report = estimator.fit(m.reshape(n,-1), prior, nu_limits)
        except ValueError as exc:
            return m, prior, history, str(exc)
        change = max(abs(np.log(updated.variance / prior.variance)),
                     abs(np.log(updated.ell / prior.ell)))
        record[hyper_method] = report
        record.update(log_change=float(change), relaxation=float(relaxation))
        stable = updated.nu == prior.nu and change <= outer_tol
        if relaxation < 1 and not stable:
            # Dampen in log variance and physical range while accepting the fitted discrete order.
            rho = np.exp((1 - relaxation) * np.log(prior.range) + relaxation * np.log(updated.range))
            variance = np.exp((1 - relaxation) * np.log(prior.variance) + relaxation * np.log(updated.variance))
            prior = Matern(variance, rho / np.sqrt(8 * updated.nu), updated.nu)
        else:
            prior = updated
        if stable:
            break
    # The returned field and returned prior must belong to the same conditional solve.
    m, record = solve_given(m, prior)
    status = "empirical Bayes converged" if stable else "outer iteration limit"
    if not record["success"]:
        status = "final inner solve failed"
    return m, prior, history, status
