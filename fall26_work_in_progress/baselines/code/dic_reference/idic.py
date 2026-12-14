"""Image-based reduced inversion following Kirchhoff et al. (arXiv v1)."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from .mechanics import TrialError, assemble_matrix, assemble_rows


class ImagePair:
    """Affine map from physical (x,y) to (column,row); fixed physical quadrature."""
    def __init__(self, mesh, points, weights, ref_image, def_image, affine, offset):
        self.A = np.asarray(affine, float)
        if self.A.shape != (2, 2) or abs(np.linalg.det(self.A)) < 1e-16:
            raise ValueError("A nonsingular 2 by 2 calibration is required.")
        self.origin = np.asarray(points) @ self.A.T + offset
        self.N = sparse.kron(mesh.interpolate(points), sparse.eye(2), format="csr")
        self.weight = np.broadcast_to(weights, (len(points),)).copy()
        if len(points) == 0 or np.any(self.weight <= 0):
            raise ValueError("Supply a nonempty fixed mask and positive area weights.")
        def spline(a):
            a = np.asarray(a, float)
            if a.ndim != 2 or min(a.shape) < 4 or not np.all(np.isfinite(a)):
                raise ValueError("Images must be finite 2-D arrays, at least 4 by 4.")
            return RectBivariateSpline(np.arange(a.shape[0]), np.arange(a.shape[1]), a, s=0)
        def in_bounds(xy, shape):
            return ((xy >= 0) & (xy <= np.array(shape)[::-1] - 1)).all()
        self.in_bounds = in_bounds
        if not in_bounds(self.origin, np.shape(ref_image)):
            raise ValueError("Reference mask extends beyond reference image.")
        self.reference = spline(ref_image).ev(self.origin[:, 1], self.origin[:, 0])
        self.image = spline(def_image)
        self.shape = np.shape(def_image)

    def evaluate(self, u):
        xy = self.origin + (self.N @ u).reshape(-1, 2) @ self.A.T
        if not self.in_bounds(xy, self.shape):
            raise TrialError("Warp leaves the image sensor on the fixed mask.")
        col, row = xy.T
        residual = self.image.ev(row, col) - self.reference
        dcol = self.image.ev(row, col, dy=1)
        drow = self.image.ev(row, col, dx=1)
        grad = np.column_stack((dcol, drow)) @ self.A
        n = len(residual)
        gather = sparse.csr_matrix((grad.ravel(), (np.repeat(np.arange(n), 2), np.arange(2*n))),
                                   shape=(n, 2*n))
        return residual, gather @ self.N

    def residual_curvature(self, u, weighted_residual):
        """Image second derivative in physical displacement coordinates (needed by Eq. 33)."""
        xy = self.origin + (self.N @ u).reshape(-1,2) @ self.A.T
        col, row = xy.T
        h = np.empty((len(row),2,2))
        h[:,0,0] = self.image.ev(row,col,dy=2)
        h[:,1,1] = self.image.ev(row,col,dx=2)
        h[:,0,1] = h[:,1,0] = self.image.ev(row,col,dx=1,dy=1)
        blocks = (self.A.T @ h @ self.A) * weighted_residual[:,None,None]
        n = len(row)
        diag = sparse.bsr_matrix((blocks,np.arange(n),np.arange(n+1)),shape=(2*n,2*n))
        return (self.N.T @ diag @ self.N).tocsr()


@dataclass
class Regularization:
    mesh: object
    mean: object = 0.
    l2: float = 0.
    h1: float = 0.
    tv: float = 0.
    epsilon: float = 1.

    def __post_init__(self):
        if min(self.l2, self.h1, self.tv) < 0 or self.epsilon <= 0:
            raise ValueError("Nonnegative weights and positive epsilon required.")

    def terms(self, m, w):
        mesh = self.mesh
        delta = m - self.mean
        Mpart = self.l2 * (mesh.mass @ delta)
        Kpart = self.h1 * (mesh.stiff @ m)
        grad = Mpart + Kpart
        val = 0.5 * (delta @ Mpart + m @ Kpart)
        mat = self.l2 * mesh.mass + self.h1 * mesh.stiff
        if not self.tv:
            return val, grad, mat, None
        gm = mesh.gradient(m)
        s = np.sqrt(np.einsum('ei,ei->e', gm, gm) + self.epsilon)
        z = gm / s[:, None]
        val += self.tv * (mesh.area @ s)
        gcell = np.einsum('e,ei,eai->ea', self.tv * mesh.area, z, mesh.grad)
        grad += assemble_rows(mesh.cells, gcell, mesh.n)
        sym = 0.5 * (np.einsum('ei,ej->eij', w, z) + np.einsum('ei,ej->eij', z, w))
        block = (np.eye(2) - sym) / s[:, None, None]
        local = np.einsum('e,eai,eij,ebj->eab', self.tv * mesh.area, mesh.grad, block, mesh.grad)
        mat += assemble_matrix(mesh.cells, local, mesh.n)
        return val, grad, mat, (z, block)

    def update_dual(self, w, material_step, auxiliary):
        if auxiliary is None:
            return w
        z, block = auxiliary
        step = z - w + np.einsum('eij,ej->ei', block, self.mesh.gradient(material_step))
        for i in range(55):
            candidate = w + (0.5 ** i) * step
            if np.max(np.linalg.norm(candidate, axis=1)) <= 1.0:
                return candidate
        return w.copy()


class Linearization:
    def __init__(self, model, experiments, regularizer, m, dual):
        if not experiments:
            raise ValueError("At least one image pair and load are required.")
        self.cost, self.gradient, self.reg_matrix, self.aux = regularizer.terms(m, dual)
        self.cache = []
        self.image_cost = 0.
        for load, image in experiments:
            state = model.solve(m, load)
            r, D = image.evaluate(state.u)
            weights = image.weight / len(experiments)
            self.image_cost += 0.5 * np.dot(weights, r*r)
            adj = state.inverse_tangent(D.T @ (weights*r), transpose=True)
            self.gradient -= state.parameter_transpose(adj)
            self.cache.append((state, D, weights, adj))
        self.cost += self.image_cost

    def hessian(self, v, curvature="image_gn", residual_curvatures=None):
        if curvature not in ("image_gn", "reduced_gn"):
            raise ValueError("Choose image_gn or reduced_gn.")
        out = self.reg_matrix @ v
        for j, (state, D, weights, adj) in enumerate(self.cache):
            du = -state.inverse_tangent(state.parameter_force(v))
            rhs = D.T @ (weights * (D @ du))
            if residual_curvatures is not None:
                rhs += residual_curvatures[j] @ du
            if curvature == "image_gn":
                dKt, dBt = state.curvature_changes(v, du, adj)
                rhs -= dKt
                out -= dBt
            dadj = state.inverse_tangent(rhs, transpose=True)
            out -= state.parameter_transpose(dadj)
        return out


def information_gain(model, experiments, regularizer, field, modes):
    """Local finite-mesh diagnostic from Kirchhoff Eqs. (33–34), using the exact reduced data Hessian."""
    n = model.mesh.n
    if regularizer.tv or regularizer.h1 <= 0 or regularizer.l2 <= 0:
        raise ValueError("Use a positive mass-plus-H1 precision and zero TV for the information diagnostic.")
    if not 1 <= modes <= n:
        raise ValueError("The requested number of generalized eigenvalues must be in [1,n].")
    z = np.zeros((len(model.mesh.cells),2))
    lin = Linearization(model,experiments,regularizer,field,z)
    matrices = []
    for (_,pair), (state,_,weights,_) in zip(experiments,lin.cache):
        residual, _ = pair.evaluate(state.u)
        matrices.append(pair.residual_curvature(state.u, weights*residual))
    Q = lin.reg_matrix.tocsc()
    def data_action(v):
        return lin.hessian(v,residual_curvatures=matrices) - Q@v
    if modes == n:
        dense = np.column_stack([data_action(v) for v in np.eye(n)])
        vals = eigvalsh(.5*(dense+dense.T),Q.toarray())
    else:
        H = LinearOperator((n,n),matvec=data_action,dtype=float)
        invQ = LinearOperator((n,n),matvec=splu(Q).solve,dtype=float)
        vals = eigsh(H, k=modes, M=Q, Minv=invQ, which="LA", v0=np.random.default_rng(91).normal(size=n),
                     return_eigenvectors=False, tol=1e-9)
    vals = np.sort(vals)[::-1]
    return dict(eigenvalues=vals.tolist(), modes=int(modes), dimension=n, truncated=bool(modes<n),
                sum_log1p=float(np.sum(np.log1p(vals))) if np.all(vals > -1) else None)


def truncated_cg(apply, grad, precondition, norm_dual, tol, maxiter):
    """PCG on H s = -g with curvature truncation and a dual-norm stopping test."""
    r = -grad.copy()
    z = precondition(r)
    p = z.copy()
    s = np.zeros_like(r)
    rz = r @ z
    target = tol * norm_dual(r)
    for i in range(maxiter):
        Hp = apply(p)
        curvature = p @ Hp
        if curvature <= 0:
            return (s if i else z), i + 1, "negative curvature"
        alpha = rz / curvature
        s += alpha * p
        r -= alpha * Hp
        if norm_dual(r) <= target:
            return s, i + 1, "tolerance"
        z = precondition(r)
        rz_next = r @ z
        p = z + (rz_next / rz) * p
        rz = rz_next
    return s, maxiter, "limit"


def fit_idic(model, experiments, regularizer, initial, *, curvature="image_gn",
             maxiter=80, cg_max=150, grad_tol=1e-5):
    mesh = model.mesh
    m = np.array(initial, dtype=float, copy=True)
    w = np.zeros((len(mesh.cells), 2))
    mass_lu = splu(mesh.mass.tocsc())
    def norm_dual(g):
        return np.sqrt(max(float(g @ mass_lu.solve(g)), 0.))
    history = []
    lin = Linearization(model, experiments, regularizer, m, w)
    initial_cost = max(lin.cost, np.finfo(float).tiny)
    initial_norm = max(norm_dual(lin.gradient), np.finfo(float).tiny)
    for k in range(maxiter + 1):
        norm = norm_dual(lin.gradient)
        rec = dict(iteration=k, cost=float(lin.cost), image_cost=float(lin.image_cost),
                   grad_dual=float(norm), max_dual=float(np.linalg.norm(w, axis=1).max()))
        history.append(rec)
        if norm <= grad_tol * initial_norm or norm == 0:
            return m, history, "gradient converged"
        if k == maxiter:
            break
        # Positive shift for the preconditioner only, including a usable mass metric for pure seminorms.
        shift = (1e-8*max(regularizer.h1, regularizer.tv, 1e-6)
                 if regularizer.l2 == 0 and (regularizer.h1 or regularizer.tv) else 0.)
        if not (regularizer.l2 or regularizer.h1 or regularizer.tv):
            shift = 1.
        Psolve = splu((lin.reg_matrix + shift * mesh.mass).tocsc()).solve
        eta = min(0.5, np.sqrt(max(0., lin.cost / initial_cost)))
        s, it, reason = truncated_cg(lambda v: lin.hessian(v, curvature), lin.gradient,
                                      Psolve, norm_dual, eta, cg_max)
        prod = lin.gradient @ s
        if prod >= 0:
            s = -Psolve(lin.gradient)
            prod = lin.gradient @ s
        rec.update(cg_iterations=it, cg_reason=reason, cg_rtol=float(eta))
        for tries in range(32):
            fraction = 0.5 ** tries
            step = fraction * s
            try:
                trial = Linearization(model, experiments, regularizer, m + step, w)
            except TrialError:
                continue
            if np.isfinite(trial.cost) and trial.cost <= lin.cost + 1e-4 * fraction * prod:
                break
        else:
            return m, history, "line search failed"
        w = regularizer.update_dual(w, step, lin.aux)
        m += step
        rec["step"] = fraction
        # Changing the TV dual modifies curvature only. Reuse accepted states and adjoints.
        _, _, trial.reg_matrix, trial.aux = regularizer.terms(m, w)
        lin = trial
    return m, history, "Newton iteration limit"
