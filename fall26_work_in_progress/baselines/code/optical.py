"""Secondary sensitivity experiment: encode the observed sensor displacement as two images.

K scales the original displacement noise. There is no extra camera noise or clean FE input.
"""
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, map_coordinates, spline_filter
from scipy.sparse.linalg import LinearOperator

from cohort import POINTS, X_AXIS, Y_AXIS
from coupon_femu import NU, WIDTH, rigid_basis
from dic_reference.idic import ImagePair, Regularization, fit_idic
from dic_reference.mechanics import Load, Mechanics
from weld import full_strip


MAGNIFICATION = 160.
LOAD_FACTOR = .015


class AlignedImagePair(ImagePair):
    """Image residual after the same rigid-mode removal as the processed displacement data."""
    def __init__(self, mesh, image_points, ref, deformed, affine, offset, valid):
        super().__init__(mesh, image_points, 1. / MAGNIFICATION**2, ref, deformed, affine, offset)
        keep = POINTS[valid.ravel()]
        R = rigid_basis(keep)
        N = sparse.kron(mesh.interpolate(keep), sparse.eye(2), format="csr")
        self.to_pose = np.linalg.solve(R.T @ R, (N.T @ R).T)
        self.from_pose = rigid_basis(mesh.xy)

    def evaluate(self, u):
        aligned = u - self.from_pose @ (self.to_pose @ u)
        residual, derivative = super().evaluate(aligned)
        image_pose = derivative @ self.from_pose
        operator = LinearOperator(derivative.shape, dtype=float,
                                  matvec=lambda v: derivative @ v - image_pose @ (self.to_pose @ v),
                                  rmatvec=lambda w: derivative.T @ w - self.to_pose.T @ (image_pose.T @ w))
        return residual, operator

    def residual_curvature(self, u, weighted_residual):
        def align(v):
            return v - self.from_pose @ (self.to_pose @ v)
        raw = super().residual_curvature(align(u), weighted_residual)
        def apply(v):
            w = raw @ align(v)
            return w - self.to_pose.T @ (self.from_pose.T @ w)
        return LinearOperator(raw.shape, dtype=float, matvec=apply, rmatvec=apply)


class FieldRenderedIDIC:
    def __init__(self):
        self.mesh, unit_load = full_strip()
        self.load = Load(unit_load.fixed, unit_load.values, LOAD_FACTOR * unit_load.force)
        self.model = Mechanics(self.mesh, NU, "plane_stress")
        self.N = self.mesh.interpolate(POINTS)
        self.A = np.diag([MAGNIFICATION, -MAGNIFICATION])
        self.b = np.array([9., 9. + MAGNIFICATION * WIDTH])
        self.shape = (int(np.ceil(WIDTH * MAGNIFICATION)) + 19, int(MAGNIFICATION) + 19)
        row, col = np.indices(self.shape)
        self.xy = (np.column_stack((col.ravel(), row.ravel())) - self.b) @ np.linalg.inv(self.A).T
        rng = np.random.default_rng(52020)
        self.pad = 16
        tex = gaussian_filter(rng.normal(size=(self.shape[0] + 2*self.pad, self.shape[1] + 2*self.pad)), 1.15)
        tex = .5 + .40 * np.tanh(.9 * (tex - tex.mean()) / tex.std())
        self.texture = spline_filter(tex, order=3, mode="mirror")
        self.ref = self.sample(self.xy).reshape(self.shape)

    def sample(self, points):
        pixel = points @ self.A.T + self.b + self.pad
        return map_coordinates(self.texture, pixel[:, ::-1].T, order=3, mode="mirror", prefilter=False)

    def render(self, observed, valid):
        # Nearest valid extrapolation is used only to complete the padded image. The score mask
        # removes cells touching missing sensors plus a further three-pixel erosion.
        source = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        disp = observed[tuple(source)]
        q = self.xy.copy()
        for _ in range(14):
            # Both grid spacings are 1/43, and scipy's axes follow (x, y).
            ij = np.clip(q * 43., [0., 0.], [len(X_AXIS)-1., len(Y_AXIS)-1.]).T
            interpolated = np.column_stack([map_coordinates(disp[..., c], ij, order=1, mode="nearest",
                                                            prefilter=False) for c in (0, 1)])
            nxt = self.xy - LOAD_FACTOR * interpolated
            change = float(np.max(abs(nxt - q)))
            q = nxt
        if change > 1e-8:
            raise ArithmeticError("The optical inverse map did not converge.")
        deformed = self.sample(q).reshape(self.shape)
        i, j = np.clip(np.floor(self.xy * 43.).astype(int), [0, 0], [42, 19]).T
        inside = ((self.xy >= [0., 0.]) & (self.xy <= [1., WIDTH])).all(axis=1)
        keep = inside & valid[i, j] & valid[i+1, j] & valid[i, j+1] & valid[i+1, j+1]
        keep = binary_erosion(keep.reshape(self.shape), structure=np.ones((3, 3)), iterations=3)
        return self.ref, deformed, self.xy[keep.ravel()]

    def inverse(self, ref, deformed, image_points, valid):
        pair = AlignedImagePair(self.mesh, image_points, ref, deformed, self.A, self.b, valid)
        initial = np.zeros(self.mesh.n)
        reg = Regularization(self.mesh, initial, 1e-7, 0., 5e-7, .08)
        m, history, status = fit_idic(self.model, [(self.load, pair)], reg, initial,
                                       curvature="image_gn", maxiter=100, cg_max=150, grad_tol=2e-5)
        return np.exp(self.N @ m).reshape(44, 21), dict(status=status, pixels=len(image_points),
                                                       load_factor=LOAD_FACTOR, history=history)

    def fit(self, observed, valid):
        ref, deformed, points = self.render(observed, valid)
        return self.inverse(ref, deformed, points, valid)
