"""Two-dimensional P1 mechanics. Coordinates are (x,y), vector DOFs [ux0,uy0,...]."""
from dataclasses import dataclass

import numpy as np
from matplotlib.tri import Triangulation
from scipy import sparse
from scipy.sparse.linalg import splu


class TrialError(RuntimeError):
    """The trial material or deformation did not give an admissible state."""


def assemble_rows(cells, local, size):
    return np.bincount(cells.ravel(), weights=local.ravel(), minlength=size)


def assemble_matrix(cells, local, size):
    i = np.broadcast_to(cells[:, :, None], local.shape)
    j = np.broadcast_to(cells[:, None, :], local.shape)
    return sparse.coo_matrix((local.ravel(), (i.ravel(), j.ravel())),
                             shape=(size, size)).tocsr()


class Mesh:
    def __init__(self, xy, triangles):
        self.xy = np.asarray(xy, dtype=float)
        self.cells = np.asarray(triangles, dtype=int)
        if self.xy.ndim != 2 or self.xy.shape[1] != 2 or self.cells.shape[1] != 3:
            raise ValueError("Expected (nodes,2) physical coordinates and (cells,3) triangles.")
        self.n = len(self.xy)
        if np.min(self.cells) < 0 or np.max(self.cells) >= self.n:
            raise ValueError("Triangle index out of range.")
        x = self.xy[self.cells]
        edges = x[:, 1:] - x[:, :1]
        self.area = 0.5 * np.abs(np.linalg.det(edges))
        if np.any(self.area <= 0):
            raise ValueError("Degenerate triangle.")
        gradients12 = np.linalg.inv(edges).transpose(0, 2, 1)
        self.grad = np.concatenate((-gradients12.sum(axis=1, keepdims=True), gradients12), axis=1)
        self.dofs = (2 * self.cells[:, :, None] + np.arange(2)).reshape(-1, 6)
        self.G = np.zeros((len(self.cells), 2, 2, 6))
        for comp in range(2):
            self.G[:, comp, :, comp::2] = self.grad.transpose(0, 2, 1)
        self.mass = assemble_matrix(self.cells, self.area[:, None, None] *
                                    (np.ones((3, 3)) + np.eye(3)) / 12, self.n)
        self.stiff = assemble_matrix(self.cells, self.area[:, None, None] *
                                     np.einsum('eai,ebi->eab', self.grad, self.grad), self.n)

    def interpolate(self, points):
        """Sparse P1 evaluation using the supplied connectivity. Reject outside points."""
        points = np.asarray(points, dtype=float)
        finder = Triangulation(*self.xy.T, triangles=self.cells).get_trifinder()
        elem = finder(*points.T)
        if (elem < 0).any():
            raise ValueError("Point outside supplied triangles.")
        delta = points - self.xy[self.cells[elem, 0]]
        bary = np.einsum('eai,ei->ea', self.grad[elem], delta)
        bary[:, 0] += 1.0
        rows = np.repeat(np.arange(len(points)), 3)
        return sparse.csr_matrix((bary.ravel(), (rows, self.cells[elem].ravel())),
                                 shape=(len(points), self.n))

    def strain_gradient(self, u):
        return np.einsum('eija,ea->eij', self.G, u[self.dofs])

    def gradient(self, m):
        return np.einsum('eai,ea->ei', self.grad, m[self.cells])


@dataclass
class Load:
    fixed: np.ndarray
    values: np.ndarray
    force: np.ndarray   # assembled external nodal force, same physical units as reactions


quad = (np.ones((3, 3)) + 3 * np.eye(3)) / 6
eye = np.eye(2)
I4 = np.einsum('ik,jl->ijkl', eye, eye)


class Mechanics:
    def __init__(self, mesh, poisson, reduction, law="linear", thickness=1.0):
        if not -1 < poisson < 0.5 or thickness <= 0:
            raise ValueError("Invalid Poisson ratio or thickness.")
        if reduction not in ("plane_stress", "plane_strain") or law not in ("linear", "neo_hookean"):
            raise ValueError("Unknown reduction or law.")
        if law == "neo_hookean" and reduction != "plane_strain":
            raise ValueError("The implemented finite-strain reduction is plane strain.")
        self.mesh, self.law = mesh, law
        self.vol = mesh.area * thickness
        self.mu = 1 / (2 * (1 + poisson))
        self.lam = (poisson / (1 - poisson**2) if reduction == "plane_stress"
                    else poisson / ((1 + poisson) * (1 - 2 * poisson)))

    def material(self, m):
        sampled = m[self.mesh.cells] @ quad.T
        if not np.all(np.isfinite(sampled)) or np.max(np.abs(sampled)) > 150:
            raise TrialError("Log-modulus outside the supported floating-point range.")
        return np.exp(sampled)

    def response(self, gradient):
        """Stress and material tangent at E=1, using first Piola stress at finite strain."""
        mu, lam = self.mu, self.lam
        if self.law == "linear":
            stress = mu * (gradient + gradient.transpose(0, 2, 1))
            stress += lam * np.trace(gradient, axis1=1, axis2=2)[:, None, None] * eye
            tangent = (mu * (I4 + I4.transpose(0, 1, 3, 2)) +
                       lam * np.einsum('ij,kl->ijkl', eye, eye))
            return stress, np.broadcast_to(tangent, (len(stress),) + tangent.shape)
        F = gradient + eye
        det = np.linalg.det(F)
        if np.any(det <= 0):
            raise TrialError("Inverted element in nonlinear solve.")
        invT = np.linalg.inv(F).transpose(0, 2, 1)
        c = mu - lam * np.log(det)
        stress = mu * F - c[:, None, None] * invT
        tangent = (mu * I4 + lam * np.einsum('eij,ekl->eijkl', invT, invT) +
                   np.einsum('e,eil,ekj->eijkl', c, invT, invT))
        return stress, tangent

    def tangent_change(self, gradient, increment):
        """Directional derivative of the finite-strain tangent at unit modulus."""
        F = eye + gradient
        Z = np.linalg.inv(F).transpose(0, 2, 1)
        dZ = -Z @ increment.transpose(0, 2, 1) @ Z
        logJdot = np.einsum('eij,eij->e', Z, increment)
        c = self.mu - self.lam * np.log(np.linalg.det(F))
        return (self.lam * (np.einsum('eij,ekl->eijkl', dZ, Z) +
                            np.einsum('eij,ekl->eijkl', Z, dZ)) +
                np.einsum('e,eil,ekj->eijkl', c, dZ, Z) +
                np.einsum('e,eil,ekj->eijkl', c, Z, dZ) -
                self.lam * np.einsum('e,eil,ekj->eijkl', logJdot, Z, Z))

    def scatter_stress(self, stress):
        local = np.einsum('e,eija,eij->ea', self.vol, self.mesh.G, stress)
        return assemble_rows(self.mesh.dofs, local, 2 * self.mesh.n)

    def solve(self, m, load):
        E = self.material(np.asarray(m))
        weights = E.mean(axis=1)
        mesh = self.mesh
        size = 2 * mesh.n
        fixed = np.asarray(load.fixed, int)
        if len(np.unique(fixed)) != len(fixed) or (fixed < 0).any() or (fixed >= size).any():
            raise ValueError("Invalid prescribed displacement indices.")
        if np.shape(load.force) != (size,) or np.shape(load.values) != fixed.shape:
            raise ValueError("Load dimensions are inconsistent with the mesh.")
        free = np.setdiff1d(np.arange(size), fixed)
        u = np.zeros(size)
        u[fixed] = load.values
        scale = None
        for _ in range(35):
            H = mesh.strain_gradient(u)
            stress, tangent = self.response(H)
            internal = self.scatter_stress(weights[:, None, None] * stress)
            residual = (internal - load.force)[free]
            local = np.einsum('e,eija,eijkl,eklb->eab', self.vol * weights, mesh.G,
                              tangent, mesh.G, optimize=True)
            K = assemble_matrix(mesh.dofs, local, size)[free][:, free].tocsc()
            try:
                lu = splu(K)
            except RuntimeError as exc:
                raise TrialError("Singular equilibrium tangent. Check rigid modes and constraints.") from exc
            norm = np.linalg.norm(residual)
            if scale is None:
                scale = max(norm, np.linalg.norm(load.force[free]), 1e-14)
            if norm <= 1e-10 * scale + 1e-14:
                return State(self, u, free, lu, E, H, stress, tangent)
            step = lu.solve(-residual)
            if self.law == "linear":
                u[free] += step
                # The elastic tangent is independent of u.
                H = mesh.strain_gradient(u)
                return State(self, u, free, lu, E, H, self.response(H)[0], tangent)
            for half in range(20):
                trial = u.copy()
                trial[free] += (0.5 ** half) * step
                try:
                    P, _ = self.response(mesh.strain_gradient(trial))
                except TrialError:
                    continue
                trial_res = self.scatter_stress(weights[:, None, None] * P) - load.force
                if np.linalg.norm(trial_res[free]) < norm:
                    u = trial
                    break
            else:
                raise TrialError("Nonlinear equilibrium backtracking failed.")
        raise TrialError("Nonlinear equilibrium iteration limit.")


class State:
    def __init__(self, model, u, free, lu, E, H, stress, tangent):
        self.model, self.mesh = model, model.mesh
        self.u, self.free, self.lu = u, free, lu
        self.E, self.H, self.P, self.D = E, H, stress, tangent
        self.meanE = E.mean(axis=1)
        self.gradE = E @ quad / len(quad)

    def inverse_tangent(self, rhs, transpose=False):
        out = np.zeros_like(self.u)
        out[self.free] = self.lu.solve(rhs[self.free], trans="T" if transpose else "N")
        return out

    def material_direction(self, v):
        return np.einsum('ea,ea->e', self.gradE, v[self.mesh.cells])

    def parameter_force(self, v):
        return self.model.scatter_stress(self.material_direction(v)[:, None, None] * self.P)

    def parameter_transpose(self, adj):
        cell_work = np.einsum('eij,eij->e', self.mesh.strain_gradient(adj), self.P)
        local = (self.model.vol * cell_work)[:, None] * self.gradE
        return assemble_rows(self.mesh.cells, local, self.mesh.n)

    def curvature_changes(self, v, du, adj):
        """Return (dR_u)^T adj and (dR_m)^T adj for the image-only Hessian approximation."""
        dH = self.mesh.strain_gradient(du)
        Ha = self.mesh.strain_gradient(adj)
        dEv = self.material_direction(v)
        delta_K_stress = dEv[:, None, None] * np.einsum('eijkl,ekl->eij', self.D, Ha)
        if self.model.law == "neo_hookean":
            dD = self.model.tangent_change(self.H, dH)
            delta_K_stress += self.meanE[:, None, None] * np.einsum('eijkl,ekl->eij', dD, Ha)
        dKt = self.model.scatter_stress(delta_K_stress)
        dgradE = (self.E * (v[self.mesh.cells] @ quad.T)) @ quad / len(quad)
        work = np.einsum('eij,eij->e', self.P, Ha)
        dwork = np.einsum('eij,eijkl,ekl->e', Ha, self.D, dH)
        local = self.model.vol[:, None] * (work[:, None] * dgradE + dwork[:, None] * self.gradE)
        return dKt, assemble_rows(self.mesh.cells, local, self.mesh.n)

    def section_force(self, section_area, direction):
        """Eq. (13) and its two partial derivatives for linear elasticity, physical area."""
        if self.model.law != "linear":
            raise ValueError("Eq. (13) is defined here for small-strain Cauchy stress.")
        n = np.asarray(direction, float)
        if not np.isclose(n @ n, 1) or section_area <= 0:
            raise ValueError("Positive section area and a unit loading direction required.")
        N = np.outer(n, n)
        w = section_area * self.mesh.area / self.mesh.area.sum()
        projection = np.einsum('ij,eij->e', N, self.P)
        force = np.dot(w * self.meanE, projection)
        local_m = (w * projection)[:, None] * self.gradE
        gm = assemble_rows(self.mesh.cells, local_m, self.mesh.n)
        local_u = np.einsum('e,ij,eijkl,ekla->ea', w * self.meanE, N, self.D, self.mesh.G)
        gu = assemble_rows(self.mesh.dofs, local_u, len(self.u))
        return force, gu, gm
