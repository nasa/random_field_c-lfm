"""Banded P1 plane-stress mechanics for a strip numbered along its short axis."""
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky_banded, cho_solve_banded

from dic_reference.mechanics import TrialError, quad


class ElasticModel:
    def __init__(self, mesh, poisson, fixed):
        self.mesh = mesh
        constitutive = np.array([[1., poisson, 0.], [poisson, 1., 0.],
                                 [0., 0., .5 * (1. - poisson)]]) / (1. - poisson**2)
        strain = np.stack((mesh.G[:, 0, 0], mesh.G[:, 1, 1],
                           mesh.G[:, 0, 1] + mesh.G[:, 1, 0]), axis=1)
        self.element_k = (strain.transpose(0, 2, 1) @ constitutive @ strain) * mesh.area[:, None, None]
        self.axial_stress = constitutive[0] @ strain
        self.fixed = np.asarray(fixed)
        self.n_dof = 2 * mesh.n
        self.free = np.setdiff1d(np.arange(self.n_dof), self.fixed)
        local = np.full(self.n_dof, -1, dtype=int)
        local[self.free] = np.arange(len(self.free))
        nodes = local[mesh.dofs]
        rows = nodes[:, :, None]
        cols = nodes[:, None, :]
        lower = (rows >= cols) & (cols >= 0)
        offset = rows - cols
        self.band_shape = (int(offset[lower].max()) + 1, len(self.free))
        self.band_indices = (offset * len(self.free) + cols)[lower]
        self.entries = self.element_k[lower]
        self.cell_indices = np.nonzero(lower)[0]
        self.area_weight = mesh.area / mesh.area.sum()

    def solve(self, m, load):
        if not np.array_equal(load.fixed, self.fixed):
            raise ValueError("Band structure and boundary supports differ.")
        sampled = m[self.mesh.cells] @ quad.T
        if not np.isfinite(sampled).all() or np.abs(sampled).max() > 150.:
            raise TrialError("Log modulus outside the numerical range.")
        E = np.exp(sampled)
        means = E.mean(axis=1)
        band = np.bincount(self.band_indices, self.entries * means[self.cell_indices],
                           minlength=int(np.prod(self.band_shape))).reshape(self.band_shape)
        try:
            factor = cholesky_banded(band, lower=True, check_finite=False)
        except np.linalg.LinAlgError as exc:
            raise TrialError("The free elastic stiffness is numerically singular.") from exc

        u = np.zeros(self.n_dof)
        u[self.fixed] = load.values
        fixed_internal = np.einsum("eij,ej->ei", self.element_k, u[self.mesh.dofs])
        forces = np.bincount(self.mesh.dofs.ravel(), (means[:, None] * fixed_internal).ravel(),
                             minlength=self.n_dof)
        u[self.free] = cho_solve_banded((factor, True), (load.force - forces)[self.free],
                                        check_finite=False)
        return ElasticState(self, u, factor, means, E @ quad / 3.)


class ElasticState:
    def __init__(self, model, u, factor, means, derivative):
        self.model = model
        self.u = u
        self.factor = factor
        self.means = means
        self.derivative = derivative
        self.unit_internal = np.einsum("eij,ej->ei", model.element_k, u[model.mesh.dofs])

    def inverse_tangent(self, rhs, transpose=False):
        # The linear elastic tangent is symmetric.
        output = np.zeros_like(rhs)
        free = self.model.free
        output[free] = cho_solve_banded((self.factor, True), rhs[free], check_finite=False)
        return output

    def parameter_transpose(self, adjoint):
        mesh = self.model.mesh
        work = np.einsum("ei,ei->e", self.unit_internal, adjoint[mesh.dofs])
        return np.bincount(mesh.cells.ravel(), (work[:, None] * self.derivative).ravel(),
                           minlength=mesh.n)

    def sensitivity(self, basis):
        """Return the derivative of displacement with respect to all material coefficients."""
        mesh = self.model.mesh
        change = np.einsum("ej,ejp->ep", self.derivative, basis[mesh.cells])
        cells = np.repeat(np.arange(len(mesh.cells)), 6)
        spread = sparse.csr_matrix((self.unit_internal.ravel(), (mesh.dofs.ravel(), cells)),
                                   shape=(self.model.n_dof, len(mesh.cells)))
        return -self.inverse_tangent(spread @ change)

    def section_force(self, area, direction):
        if not np.array_equal(direction, [1., 0.]):
            raise ValueError("This strip force acts in the axial direction.")
        mesh = self.model.mesh
        weight = area * self.model.area_weight
        stress = np.einsum("ei,ei->e", self.model.axial_stress, self.u[mesh.dofs])
        force = np.dot(weight * self.means, stress)
        gu = np.bincount(mesh.dofs.ravel(),
                         ((weight * self.means)[:, None] * self.model.axial_stress).ravel(),
                         minlength=self.model.n_dof)
        gm = np.bincount(mesh.cells.ravel(), ((weight * stress)[:, None] * self.derivative).ravel(),
                         minlength=mesh.n)
        return force, gu, gm
