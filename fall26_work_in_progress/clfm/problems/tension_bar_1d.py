"""
1D Tension Bar Problem: Uniaxial bar with spatially-varying elastic modulus.

Physics: (E(x) u'(x))' = 0 on x ∈ [0, L]
Boundary conditions: u(0) = 0, E(x) u'(x) = σ at both ends
where u is displacement, E is elastic modulus, σ is applied stress.

Consequence: E(x) u'(x) = σ everywhere, so E = σ/u'
Inverse problem: given u at sensors, infer E(x).

Four generator variants (ported from TensorFlow PI-GAN code):
1. generate_U_and_E_trig: smooth sinusoidal E (intrinsic dim 1)
2. generate_U_and_E_discontinuous_weld: piecewise constant E (intrinsic dim 2)
3. generate_U_and_E_smooth_weld: smooth weld with HAZ (intrinsic dim 4)
4. generate_U_and_E_three_zone: asymmetric three-zone weld, separate left/right parent E (intrinsic dim 7)
"""

import json
import math

import torch
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from typing import Literal, Optional

from clfm.utils.grid import RectangularGrid


# ============================================================================
# Generators (ported from TensorFlow, exact reproduction)
# ============================================================================

def generate_U_and_E_trig(
    x: np.ndarray,
    length: float,
    stress: float,
    seed: Optional[int] = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Smooth sinusoidal E with random phase (intrinsic dimension 1).

    Exact port from TensorFlow original:
        theta = np.random.beta(1, 1, size=(x.shape[0], 1))
        a = 3 * np.pi / length
        b = np.pi / 2 * (theta - 0.5)
        c = 0.5
        U = stress * (1.2 * x - c * cos(a * x + b) / a + c * cos(b) / a)
        E = 1 / (1.2 + c * sin(a * x + b))

    Parameters
    ----------
    x : np.ndarray
        Shape (n_samples, n_sensors). Sensor locations for each sample.
    length : float
        Domain length L.
    stress : float
        Applied stress σ.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    U : np.ndarray
        Displacement field, shape (n_samples, n_sensors).
    E : np.ndarray
        Elastic modulus field, shape (n_samples, n_sensors).
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    if x.ndim != 2:
        raise ValueError("x should be 2D (n_samples, n_sensors)")

    # Random phase parameter
    theta = rng.beta(1, 1, size=(x.shape[0], 1))

    # Constants from original
    a = 3 * np.pi / length
    b = np.pi / 2 * (theta - 0.5)
    c = 0.5

    # Fields
    U = stress * (1.2 * x - c * np.cos(a * x + b) / a + c * np.cos(b) / a)
    E = 1 / (1.2 + c * np.sin(a * x + b))

    return U.astype(np.float32), E.astype(np.float32)


def generate_U_and_E_discontinuous_weld(
    x: np.ndarray,
    length: float,
    stress: float,
    seed: Optional[int] = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Piecewise constant E: parent | weld | parent (intrinsic dimension 2).

    Exact port from TensorFlow original. E has two jumps at weld interfaces.
    U is piecewise linear (continuous with kinks at interfaces).

    Parameters from original:
        e_parent = 1.0 (fixed)
        min_width_ratio = 0.15
        max_width_ratio = 0.25
        mean_E_ratio = 0.75
        std_E_ratio = 0.025

    Random parameters per sample:
        weld width ~ Beta(2,2) scaled to [0.15, 0.25] * L
        e_weld ~ N(0.75, 0.025)

    Parameters
    ----------
    x : np.ndarray
        Shape (n_samples, n_sensors). Sensor locations for each sample.
    length : float
        Domain length L.
    stress : float
        Applied stress σ.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    U : np.ndarray
        Displacement field, shape (n_samples, n_sensors).
    E : np.ndarray
        Elastic modulus field, shape (n_samples, n_sensors).
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    if x.ndim != 2:
        raise ValueError("x should be 2D (n_samples, n_sensors)")

    # Parameters from original
    e_parent = 1.0
    min_width_ratio = 0.15
    max_width_ratio = 0.25
    mean_E_ratio = 0.75
    std_E_ratio = 0.025

    U_list = []
    E_list = []

    for xx in x:
        # Random weld parameters
        width = (rng.beta(2, 2) * (max_width_ratio - min_width_ratio)
                 + min_width_ratio) * length
        e_weld = rng.normal(mean_E_ratio, std_E_ratio) * e_parent

        # Weld location (centered)
        x_weld_l = (length - width) / 2
        x_weld_r = x_weld_l + width

        # Piecewise constant E
        e = np.full(xx.shape, e_parent)
        e[xx > x_weld_l] = e_weld
        e[xx > x_weld_r] = e_parent

        # Piecewise linear U (continuous with slope jumps)
        du_parent = stress / e_parent
        du_weld = stress / e_weld
        xp = [0, x_weld_l, x_weld_r, length]
        up = [0, x_weld_l * du_parent,
              x_weld_l * du_parent + width * du_weld,
              2 * x_weld_l * du_parent + width * du_weld]
        u = np.interp(xx, xp, up)

        E_list.append(e)
        U_list.append(u)

    E = np.array(E_list, dtype=np.float32)
    U = np.array(U_list, dtype=np.float32)

    return U, E


def generate_U_and_E_smooth_weld(
    x: np.ndarray,
    length: float,
    stress: float,
    seed: Optional[int] = None,
    nint: int = 10000
) -> tuple[np.ndarray, np.ndarray]:
    """
    Smooth weld with heat-affected zone (HAZ), C¹ cubic transition (intrinsic dim 4).

    Exact port from TensorFlow original. E has smooth cubic transitions in HAZ regions,
    symmetric about L/2. U computed by numerical integration of σ/E.

    Parameters from original:
        parent_mean_E = 1.0
        parent_std_E = 0.005
        weld_mean_E = 0.8
        weld_std_E = 0.01
        min_weld_width_ratio = 0.125
        max_weld_width_ratio = 0.2
        min_haz_width_ratio = 1.0
        max_haz_width_ratio = 1.5

    Random parameters per sample (intrinsic dim 4):
        e_parent ~ N(1.0, 0.005)
        e_weld ~ N(0.8, 0.01)
        weld_width ~ Beta(2,2) scaled to [0.125, 0.2] * L
        haz_width ~ Beta(2,2) scaled to [1.0, 1.5] * weld_width

    Cubic transition: E continuous with E' = 0 at x1 (parent→weld) and x2 (weld boundary).

    Parameters
    ----------
    x : np.ndarray
        Shape (n_samples, n_sensors). Sensor locations for each sample.
    length : float
        Domain length L.
    stress : float
        Applied stress σ.
    seed : int, optional
        Random seed for reproducibility.
    nint : int
        Number of integration points for computing U. Default 10000 from original.

    Returns
    -------
    U : np.ndarray
        Displacement field, shape (n_samples, n_sensors).
    E : np.ndarray
        Elastic modulus field, shape (n_samples, n_sensors).
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    if x.ndim != 2:
        raise ValueError("x should be 2D (n_samples, n_sensors)")

    # Parameters from original
    parent_mean_E = 1.0
    parent_std_E = 0.005
    weld_mean_E = 0.8
    weld_std_E = 0.01
    min_weld_width_ratio = 0.125
    max_weld_width_ratio = 0.2
    min_haz_width_ratio = 1.0
    max_haz_width_ratio = 1.5

    U_list = []
    E_list = []

    for xx in x:
        # Random parameters (4 intrinsic dimensions)
        weld_width = (rng.beta(2, 2) * (max_weld_width_ratio - min_weld_width_ratio)
                      + min_weld_width_ratio) * length
        haz_width = (rng.beta(2, 2) * (max_haz_width_ratio - min_haz_width_ratio)
                     + min_haz_width_ratio) * weld_width
        e_parent = rng.normal(parent_mean_E, parent_std_E)
        e_weld = rng.normal(weld_mean_E, weld_std_E)

        # Transition points (symmetric about L/2)
        x2 = (length - weld_width) / 2  # Start of weld
        x1 = x2 - haz_width  # Start of HAZ

        # Cubic polynomial coefficients for HAZ transition
        # Solve: E(x1) = e_parent, E(x2) = e_weld, E'(x1) = 0, E'(x2) = 0
        A = np.array([[1, x1, x1**2, x1**3],
                      [1, x2, x2**2, x2**3],
                      [0, 1, 2*x1, 3*(x1**2)],
                      [0, 1, 2*x2, 3*(x2**2)]])
        b = np.array([[e_parent, e_weld, 0, 0]]).T
        c = np.linalg.solve(A, b).flatten()

        # E function (exploit symmetry about L/2)
        def E_func(xxx):
            if xxx > length/2:
                return E_func(length - xxx)
            if xxx <= x1:
                return e_parent
            if xxx >= x2:
                return e_weld
            return c[0] + c[1]*xxx + c[2]*(xxx**2) + c[3]*(xxx**3)

        # Evaluate E at sensors
        e = np.array([E_func(xi) for xi in xx])

        # Compute U by numerical integration of σ/E
        # Original uses 10000 points for integration
        u_int = [0]
        x_int = [0]
        dx = length / nint
        for i in range(nint):
            x_int.append(x_int[-1] + dx)
            # Midpoint rule
            e_int = E_func((x_int[-1] + x_int[-2]) / 2)
            du = stress / e_int * dx
            u_int.append(u_int[-1] + du)

        # Interpolate U to sensor locations
        u = np.interp(xx, x_int, u_int)

        E_list.append(e)
        U_list.append(u)

    E = np.array(E_list, dtype=np.float32)
    U = np.array(U_list, dtype=np.float32)

    return U, E


# ============================================================================
# Three-zone generator
# ============================================================================

THREE_ZONE_PRIOR_DEFAULTS = dict(
    e_left_mean=0.966,    e_left_std=0.005,
    e_weld_mean=0.98,     e_weld_std=0.01,
    e_right_mean=1.0,     e_right_std=0.005,
    centre_min=0.47,      centre_max=0.53,
    weld_width_min=0.125, weld_width_max=0.2,
    haz_ratio_min=1.0,    haz_ratio_max=1.5,
)

_THREE_ZONE_PRIOR_KEYS = frozenset(THREE_ZONE_PRIOR_DEFAULTS)


def generate_U_and_E_three_zone(
    x: np.ndarray,
    length: float,
    stress: float,
    seed: Optional[int] = None,
    nint: int = 10000,
    return_params: bool = False,
    **priors,
) -> tuple:
    """
    Asymmetric three-zone weld: separate left/right parent moduli, C¹ cubic HAZ
    transitions, no symmetry (intrinsic dim 7).

    Random parameters per sample (draw order matters for RNG reproducibility):
        weld_width  ~ Beta(2,2) scaled to [weld_width_min, weld_width_max] * L
        haz_left    ~ Beta(2,2) scaled to [haz_ratio_min, haz_ratio_max] * weld_width
        haz_right   ~ Beta(2,2) scaled to [haz_ratio_min, haz_ratio_max] * weld_width
        centre      ~ Beta(2,2) scaled to [centre_min, centre_max] * L
        e_left      ~ N(e_left_mean, e_left_std)
        e_weld      ~ N(e_weld_mean, e_weld_std)
        e_right     ~ N(e_right_mean, e_right_std)

    Geometry:
        a2 = centre - weld_width/2   (left weld boundary)
        a1 = a2 - haz_left           (left HAZ start)
        b1 = centre + weld_width/2   (right weld boundary)
        b2 = b1 + haz_right          (right HAZ end)

    Raises ValueError if a1 < 0 or b2 > length for any sample.

    Parameters
    ----------
    x : np.ndarray
        Shape (n_samples, n_sensors). Sensor locations.
    length : float
        Domain length L.
    stress : float
        Applied stress σ.
    seed : int, optional
        Random seed for reproducibility.
    nint : int
        Number of integration points. Default 10000.
    return_params : bool
        If True, also return an (n_samples, 7) float64 params array with columns
        [e_left, e_weld, e_right, centre, weld_width, haz_left, haz_right].
    **priors
        Override any key in THREE_ZONE_PRIOR_DEFAULTS. Unknown keys raise ValueError.

    Returns
    -------
    U : np.ndarray, float32, (n_samples, n_sensors)
    E : np.ndarray, float32, (n_samples, n_sensors)
    params : np.ndarray, float64, (n_samples, 7)  — only if return_params=True
    """
    unknown = set(priors) - _THREE_ZONE_PRIOR_KEYS
    if unknown:
        raise ValueError(f"Unknown prior keys: {unknown}")
    p = {**THREE_ZONE_PRIOR_DEFAULTS, **priors}

    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    if x.ndim != 2:
        raise ValueError("x should be 2D (n_samples, n_sensors)")

    U_list = []
    E_list = []
    params_list = []

    for xx in x:
        # Draw in strict order
        weld_width = (rng.beta(2, 2) * (p['weld_width_max'] - p['weld_width_min'])
                      + p['weld_width_min']) * length
        haz_left   = (rng.beta(2, 2) * (p['haz_ratio_max'] - p['haz_ratio_min'])
                      + p['haz_ratio_min']) * weld_width
        haz_right  = (rng.beta(2, 2) * (p['haz_ratio_max'] - p['haz_ratio_min'])
                      + p['haz_ratio_min']) * weld_width
        centre     = (rng.beta(2, 2) * (p['centre_max'] - p['centre_min'])
                      + p['centre_min']) * length
        e_left  = rng.normal(p['e_left_mean'],  p['e_left_std'])
        e_weld  = rng.normal(p['e_weld_mean'],  p['e_weld_std'])
        e_right = rng.normal(p['e_right_mean'], p['e_right_std'])

        a2 = centre - weld_width / 2
        a1 = a2 - haz_left
        b1 = centre + weld_width / 2
        b2 = b1 + haz_right

        if a1 < 0:
            raise ValueError(
                f"a1={a1:.6g} < 0: weld too wide or placed too far left "
                f"(centre={centre:.4g}, weld_width={weld_width:.4g}, haz_left={haz_left:.4g})"
            )
        if b2 > length:
            raise ValueError(
                f"b2={b2:.6g} > length={length}: weld too wide or placed too far right "
                f"(centre={centre:.4g}, weld_width={weld_width:.4g}, haz_right={haz_right:.4g})"
            )

        # Cubic coefficient vectors for each HAZ
        def _cubic_coeffs(p1, p2, v1, v2):
            """Return 4 polynomial coefficients c such that
            poly(p1)=v1, poly(p2)=v2, poly'(p1)=0, poly'(p2)=0."""
            A = np.array([[1, p1, p1**2, p1**3],
                          [1, p2, p2**2, p2**3],
                          [0, 1, 2*p1,  3*p1**2],
                          [0, 1, 2*p2,  3*p2**2]])
            b = np.array([v1, v2, 0.0, 0.0])
            return np.linalg.solve(A, b)

        c_left  = _cubic_coeffs(a1, a2, e_left,  e_weld)
        c_right = _cubic_coeffs(b1, b2, e_weld, e_right)

        def E_func(xi):
            if xi <= a1:
                return e_left
            if xi < a2:
                return c_left[0] + c_left[1]*xi + c_left[2]*xi**2 + c_left[3]*xi**3
            if xi <= b1:
                return e_weld
            if xi < b2:
                return c_right[0] + c_right[1]*xi + c_right[2]*xi**2 + c_right[3]*xi**3
            return e_right

        # Evaluate E at sensors
        e = np.array([E_func(xi) for xi in xx])

        # Integrate σ/E by midpoint rule on nint cells
        u_int = [0.0]
        x_int = [0.0]
        dx = length / nint
        for i in range(nint):
            x_int.append(x_int[-1] + dx)
            e_mid = E_func((x_int[-1] + x_int[-2]) / 2)
            u_int.append(u_int[-1] + stress / e_mid * dx)

        u = np.interp(xx, x_int, u_int)

        E_list.append(e)
        U_list.append(u)
        params_list.append([e_left, e_weld, e_right, centre, weld_width, haz_left, haz_right])

    E = np.array(E_list, dtype=np.float32)
    U = np.array(U_list, dtype=np.float32)

    if return_params:
        return U, E, np.array(params_list, dtype=np.float64)
    return U, E


# ============================================================================
# Measurement model helpers
# ============================================================================

def _apply_smoothing_kernel(
    U_fine: np.ndarray,
    x_fine: np.ndarray,
    x_sensor_1d: np.ndarray,
    smoothing_kernel: str,
    smoothing_length: float,
) -> np.ndarray:
    """Apply finite spatial-resolution kernel H to fine-grid displacements.

    Extends u linearly at both ends by n_half points (the kernel half-support),
    convolves with the full normalized kernel (no truncation at boundaries),
    then interpolates to sensor locations.

    Returns (N, num_sensors) float32 array.
    """
    N, F = U_fine.shape
    dx = float(x_fine[1] - x_fine[0])

    if smoothing_kernel == "boxcar":
        n_half = math.ceil(smoothing_length / (2.0 * dx))
        kernel = np.ones(2 * n_half + 1)
        kernel /= kernel.sum()
    elif smoothing_kernel == "gaussian":
        sigma = smoothing_length
        n_half = math.ceil(4.0 * sigma / dx)
        k = np.arange(-n_half, n_half + 1, dtype=np.float64)
        kernel = np.exp(-(k * dx) ** 2 / (2.0 * sigma ** 2))
        kernel /= kernel.sum()
    else:
        raise ValueError(f"Unknown smoothing_kernel: {smoothing_kernel!r}")

    num_sensors = len(x_sensor_1d)
    out = np.empty((N, num_sensors), dtype=np.float32)

    for i in range(N):
        u = U_fine[i].astype(np.float64)
        slope_left = (u[1] - u[0]) / dx
        slope_right = (u[-1] - u[-2]) / dx
        left_ext = u[0] + slope_left * np.arange(-n_half, 0, dtype=np.float64) * dx
        right_ext = u[-1] + slope_right * np.arange(1, n_half + 1, dtype=np.float64) * dx
        u_ext = np.concatenate([left_ext, u, right_ext])
        u_conv = np.convolve(u_ext, kernel, mode="valid")  # length F
        out[i] = np.interp(x_sensor_1d, x_fine, u_conv).astype(np.float32)

    return out


def _build_corr_matrix(
    x_sensor_1d: np.ndarray,
    corr_kernel: str,
    corr_length: float,
) -> np.ndarray:
    """Return (S, S) float64 normalized spatial correlation matrix."""
    D = np.abs(x_sensor_1d[:, None] - x_sensor_1d[None, :])
    if corr_kernel == "exponential":
        return np.exp(-D / corr_length)
    elif corr_kernel == "squared_exponential":
        return np.exp(-D ** 2 / (2.0 * corr_length ** 2))
    else:
        raise ValueError(f"Unknown corr_kernel: {corr_kernel!r}")


def _sample_corr_noise_eigh(
    R_mat: np.ndarray,
    sigma_noise: float,
    N: int,
    R_reps: int,
    num_sensors: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Sample (N, R_reps, num_sensors) float32 correlated noise via symmetric eigendecomposition.

    Clips negative eigenvalues to 0 instead of Cholesky+jitter, which is
    numerically stable for squared-exponential kernels at small sensor separation.
    """
    R_t = torch.tensor(R_mat, dtype=torch.float64)
    vals, vecs = torch.linalg.eigh(R_t)
    vals = vals.clamp(min=0.0)
    L = vecs @ torch.diag(vals.sqrt())  # (S, S) float64

    result = torch.zeros(N, R_reps, num_sensors, dtype=torch.float32)
    for i in range(N):
        for r in range(R_reps):
            z = torch.randn(num_sensors, generator=gen)
            result[i, r] = (sigma_noise * (L @ z.double())).float()
    return result


def _build_subset_noise_matrix(
    x_sensor_1d: np.ndarray,
    noise_width: float,
    fine_factor: int = 20,
) -> np.ndarray:
    """Return A of shape (num_sensors, M_fine) with unit-norm rows.

    noise = sigma_noise * A @ z,  z ~ N(0, I_{M_fine})  =>  cov = sigma_noise^2 * A @ A.T

    Row i averages all fine-grid points within [x_s[i] - noise_width/2,
    x_s[i] + noise_width/2], normalised to unit L2 norm so diag(A @ A.T) = 1
    exactly. noise_width is the full box width in x-units.
    """
    num_s  = len(x_sensor_1d)
    M_fine = fine_factor * num_s
    x_fine = np.linspace(float(x_sensor_1d[0]), float(x_sensor_1d[-1]), M_fine)
    A = np.zeros((num_s, M_fine), dtype=np.float64)
    for i, xs in enumerate(x_sensor_1d):
        lo, hi = xs - noise_width / 2.0, xs + noise_width / 2.0
        mask = (x_fine >= lo) & (x_fine <= hi)
        if not mask.any():
            mask[int(np.argmin(np.abs(x_fine - xs)))] = True   # nearest-point fallback
        A[i, mask] = 1.0 / math.sqrt(float(mask.sum()))
    return A


# ============================================================================
# PyTorch Dataset
# ============================================================================

class TensionBar1DDataset(Dataset):
    """
    1D tension bar dataset with spatially-varying elastic modulus.

    Generates paired (U, E) fields where:
    - U: displacement at sensors (observed)
    - E: elastic modulus (to be inferred)

    Three variants with different intrinsic dimensionality and smoothness.

    Parameters
    ----------
    N : int
        Number of samples to generate.
    num_sensors : int
        Number of sensor locations. Default 25.
    variant : {'trig', 'discontinuous_weld', 'smooth_weld', 'three_zone'}
        Generator variant to use.
    generator_kwargs : dict, optional
        Prior overrides for the three_zone generator. Raise ValueError if
        non-empty and variant != 'three_zone'.
    length : float
        Domain length L. Default 1.0.
    stress : float
        Applied stress σ. Default 1.0.
    seed : int, optional
        Random seed for reproducibility.
    samples_dir : str, optional
        If provided, load pre-generated samples instead of generating.
    """

    def __init__(
        self,
        N: int = None,
        num_sensors: int = 25,
        variant: Literal['trig', 'discontinuous_weld', 'smooth_weld', 'three_zone'] = 'smooth_weld',
        length: float = 1.0,
        stress: float = 1.0,
        seed: Optional[int] = None,
        samples_dir: Optional[str] = None,
        generator_kwargs: Optional[dict] = None,
    ):
        super().__init__()

        self.length = length
        self.stress = stress
        self.variant = variant
        self.x_min = 0.0
        self.x_max = length
        self.grid = RectangularGrid(self.x_min, self.x_max)

        # Validate generator_kwargs
        kw = generator_kwargs or {}
        if kw and variant != 'three_zone':
            raise ValueError(
                f"generator_kwargs is only valid for variant='three_zone', got {variant!r}"
            )
        self._generator_kwargs = kw

        # Select generator
        if variant == 'trig':
            self.generator_func = generate_U_and_E_trig
            self.intrinsic_dim = 1
        elif variant == 'discontinuous_weld':
            self.generator_func = generate_U_and_E_discontinuous_weld
            self.intrinsic_dim = 2
        elif variant == 'smooth_weld':
            self.generator_func = generate_U_and_E_smooth_weld
            self.intrinsic_dim = 4
        elif variant == 'three_zone':
            import functools
            self.generator_func = functools.partial(generate_U_and_E_three_zone, **kw)
            self.intrinsic_dim = 7
        else:
            raise ValueError(f"Unknown variant: {variant}")

        if samples_dir is None:
            # Generate samples
            if N is None:
                raise ValueError("N must be provided when generating samples")

            # Create sensor grid
            self.x_sensor = self.grid.dense(num_sensors).reshape(-1, 1)

            # Tile x_sensor for all samples: shape (N, num_sensors)
            x_grid = np.tile(self.x_sensor.numpy()[:, 0], (N, 1))

            # Generate (U, E) pairs; capture params for three_zone
            if variant == 'three_zone':
                U, E, _params = self.generator_func(
                    x_grid, length, stress, seed=seed, return_params=True
                )
                self.params = _params   # (N, 7) float64
            else:
                U, E = self.generator_func(x_grid, length, stress, seed=seed)
                self.params = None

            self.u_samples = torch.tensor(U, dtype=torch.float32)
            self.E_samples = torch.tensor(E, dtype=torch.float32)
        else:
            # Load pre-generated samples
            self.u_samples = torch.load(
                Path(samples_dir) / "u_samples.pt", weights_only=True
            )
            self.E_samples = torch.load(
                Path(samples_dir) / "E_samples.pt", weights_only=True
            )
            N, num_sensors = self.u_samples.shape
            self.x_sensor = self.grid.dense(num_sensors).reshape(-1, 1)
            _params_path = Path(samples_dir) / "params.npy"
            self.params = np.load(_params_path) if _params_path.exists() else None

        # Required attributes
        self.num_fields = 2
        self.N = N
        self.num_sensors = num_sensors

    def __len__(self):
        return self.N

    def __getitem__(self, idx: int):
        """Return (u_observations, sensor_locations) for training."""
        sample = (self.u_samples[idx], self.x_sensor)
        return sample

    def get_E(self, idx: int):
        """Return ground truth E for evaluation."""
        return self.E_samples[idx]

    def store_samples(self, output_dir):
        """Save samples for downstream use."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        torch.save(self.u_samples, output_dir / "u_samples.pt")
        torch.save(self.E_samples, output_dir / "E_samples.pt")
        torch.save(self.x_sensor, output_dir / "x_sensor.pt")

        # Save metadata
        metadata = {
            'N': self.N,
            'num_sensors': self.num_sensors,
            'variant': self.variant,
            'length': self.length,
            'stress': self.stress,
            'intrinsic_dim': self.intrinsic_dim,
            'generator_kwargs': getattr(self, '_generator_kwargs', {}),
        }
        torch.save(metadata, output_dir / "metadata.pt")

        if getattr(self, 'params', None) is not None:
            np.save(output_dir / "params.npy", self.params)


# ============================================================================
# Noisy Dataset with Repeated Measurements
# ============================================================================

class TensionBar1DNoisyDataset(TensionBar1DDataset):
    """
    Tension bar dataset with DIC-like measurement model: y = H u_true + e, e ~ N(0, C).

    Two independently switchable effects:
      - Finite spatial resolution (smoothing_kernel): deterministic operator H.
      - Spatially correlated additive noise (corr_kernel): independent per repetition.

    Parameters
    ----------
    R_repetitions : int
        Number of repeated noisy measurements. Default 5.
    sigma_noise : float, optional
        Absolute noise amplitude (displacement units). Mutually exclusive with noise_pct.
    noise_pct : float
        Noise std as fraction of RMS of clean U. Default 0.0.
    noise_seed : int
        Seed for noise RNG (isolated from data seed). Default 42.
    corr_kernel : {'independent', 'exponential', 'squared_exponential'}
        Spatial correlation structure of additive error. Default 'independent'.
    corr_length : float, optional
        Correlation length in physical units. Required for non-independent kernels.
    smoothing_kernel : {'none', 'boxcar', 'gaussian'}
        Spatial averaging kernel H. Default 'none'.
    smoothing_length : float, optional
        Kernel scale in physical units (full width for boxcar; std for gaussian).
    fine_grid_points : int
        Uniform fine-grid resolution for smoothing evaluation. Default 2000.
    """

    def __init__(
        self,
        *args,
        R_repetitions: int = 5,
        sigma_noise: Optional[float] = None,
        noise_pct: float = 0.0,
        noise_seed: int = 42,
        clamp_noise_at_fixed_end: bool = False,
        noise_kind: str = "independent",
        noise_width: Optional[float] = None,
        gain_std: float = 0.0,
        corr_kernel: str = "independent",   # deprecated alias for noise_kind
        corr_length: Optional[float] = None,
        smoothing_kernel: str = "none",
        smoothing_length: Optional[float] = None,
        fine_grid_points: int = 2000,
        **kwargs,
    ):
        if sigma_noise is not None and noise_pct != 0.0:
            raise ValueError("Specify either sigma_noise or noise_pct, not both.")

        # Extract data seed before super() so smoothing can re-invoke the generator.
        if "seed" in kwargs:
            _data_seed = kwargs["seed"]
        elif len(args) > 5:
            _data_seed = args[5]
        else:
            _data_seed = None

        # corr_kernel backward-compat: honour old API when noise_kind not set
        if noise_kind == "independent" and corr_kernel != "independent":
            noise_kind = corr_kernel

        super().__init__(*args, **kwargs)

        self.R_repetitions = R_repetitions
        self.smoothing_kernel = smoothing_kernel
        self.smoothing_length = smoothing_length
        self.corr_kernel = corr_kernel
        self.corr_length = corr_length
        self.noise_kind = noise_kind
        self.noise_width = noise_width
        self.gain_std = gain_std
        self._noise_pct = noise_pct
        self.clamp_noise_at_fixed_end = clamp_noise_at_fixed_end

        self.u_samples_clean = self.u_samples.clone()
        x_sensor_1d = self.x_sensor.numpy().ravel()

        # --- Smoothing (H operator) ---
        if smoothing_kernel != "none":
            _samples_dir = kwargs.get("samples_dir", None)
            if len(args) > 6 and _samples_dir is None:
                _samples_dir = args[6]
            if _samples_dir is not None:
                raise ValueError(
                    "smoothing_kernel requires a generated dataset; "
                    "samples_dir is not supported with smoothing."
                )
            x_fine = np.linspace(0.0, self.length, fine_grid_points)
            x_fine_tiled = np.tile(x_fine.reshape(1, -1), (self.N, 1))
            U_fine, E_fine = self.generator_func(
                x_fine_tiled, self.length, self.stress, seed=_data_seed
            )
            E_at_sensors = np.vstack(
                [np.interp(x_sensor_1d, x_fine, E_fine[i]) for i in range(self.N)]
            )
            assert np.allclose(
                E_at_sensors, self.E_samples.numpy(), atol=1e-4, rtol=1e-4
            ), "Fine-grid E does not reproduce sensor E_samples; check that seed is passed."
            u_smoothed_np = _apply_smoothing_kernel(
                U_fine, x_fine, x_sensor_1d, smoothing_kernel, smoothing_length
            )
            self.u_samples_smoothed = torch.from_numpy(u_smoothed_np)
        else:
            self.u_samples_smoothed = self.u_samples_clean.clone()

        # --- Noise amplitude ---
        if sigma_noise is not None:
            self.sigma_noise = float(sigma_noise)
        else:
            rms_clean = float(torch.sqrt(torch.mean(self.u_samples_clean ** 2)))
            self.sigma_noise = noise_pct * rms_clean

        # --- Repeated measurements: u_base = H u_true, same across repetitions ---
        N_samples = self.N
        num_sens = self.num_sensors

        # Noise generator (seeded noise_seed): draws are identical regardless of gain.
        gen = torch.Generator()
        gen.manual_seed(noise_seed)

        # Gain generator (seeded noise_seed + 1): separate so noise is unaffected.
        gain_gen = torch.Generator()
        gain_gen.manual_seed(noise_seed + 1)

        u_base = self.u_samples_smoothed.clone().float()

        # Per-sample gain: u_obs = (1 + g) * u_base,  g ~ N(0, gain_std^2).
        self.gain_samples = torch.zeros(N_samples)
        if gain_std > 0.0:
            g = torch.randn(N_samples, generator=gain_gen) * gain_std
            u_base = u_base * (1.0 + g.unsqueeze(1))
            self.gain_samples = g

        self.noise_A: Optional[np.ndarray] = None

        if self.sigma_noise > 0.0:
            self.u_samples_repeated = torch.zeros(N_samples, R_repetitions, num_sens)
            if noise_kind == "independent":
                for i in range(N_samples):
                    for r in range(R_repetitions):
                        noise_r = torch.randn(num_sens, generator=gen) * self.sigma_noise
                        if clamp_noise_at_fixed_end:
                            noise_r[0] = 0.0
                        self.u_samples_repeated[i, r] = u_base[i] + noise_r
            elif noise_kind == "subset":
                if noise_width is None:
                    raise ValueError("noise_kind='subset' requires noise_width")
                A = _build_subset_noise_matrix(x_sensor_1d, noise_width)
                self.noise_A = A
                A_t = torch.tensor(A, dtype=torch.float64)
                M_fine = A.shape[1]
                # Draw all N*R noise vectors at once, preserving gen state sequentially.
                z_all = torch.zeros(N_samples * R_repetitions, M_fine)
                for k in range(N_samples * R_repetitions):
                    z_all[k] = torch.randn(M_fine, generator=gen)
                noise_all = (self.sigma_noise * (z_all.double() @ A_t.T)).float()  # (N*R, S)
                if clamp_noise_at_fixed_end:
                    noise_all[:, 0] = 0.0
                noise_all = noise_all.reshape(N_samples, R_repetitions, num_sens)
                self.u_samples_repeated = (
                    u_base.unsqueeze(1).expand(-1, R_repetitions, -1).clone()
                    + noise_all
                )
            else:
                if corr_length is None:
                    raise ValueError(
                        f"corr_length must be provided for noise_kind={noise_kind!r}"
                    )
                R_mat = _build_corr_matrix(x_sensor_1d, noise_kind, corr_length)
                noise_tensor = _sample_corr_noise_eigh(
                    R_mat, self.sigma_noise, N_samples, R_repetitions, num_sens, gen
                )
                if clamp_noise_at_fixed_end:
                    noise_tensor[..., 0] = 0.0
                self.u_samples_repeated = (
                    u_base.unsqueeze(1).expand(-1, R_repetitions, -1).clone()
                    + noise_tensor
                )
        else:
            self.u_samples_repeated = u_base.unsqueeze(1).repeat(1, R_repetitions, 1)

        self.u_samples = self.u_samples_repeated[:, 0, :].clone()

        # --- Construction printout ---
        u_std_per_sensor = self.u_samples_clean.std(dim=0)
        h = float(x_sensor_1d[1] - x_sensor_1d[0]) if len(x_sensor_1d) > 1 else 0.0
        if corr_kernel == "independent" or corr_length is None or h == 0.0:
            rho_h = 0.0
        elif corr_kernel == "exponential":
            rho_h = float(np.exp(-h / corr_length))
        elif corr_kernel == "squared_exponential":
            rho_h = float(np.exp(-h ** 2 / (2.0 * corr_length ** 2)))
        else:
            rho_h = 0.0
        strain_std = (
            float(np.sqrt(2.0 * (1.0 - rho_h)) * self.sigma_noise / h)
            if h > 0.0 and self.sigma_noise > 0.0 else 0.0
        )
        print(
            f"[TensionBar1DNoisyDataset] sigma_noise = {self.sigma_noise:.4e}\n"
            f"  clean u pop-std: min = {float(u_std_per_sensor.min()):.4e}, "
            f"max = {float(u_std_per_sensor.max()):.4e}\n"
            f"  rho(h) nearest sensors = {rho_h:.4f}  "
            f"(corr_kernel={corr_kernel!r}, corr_length={corr_length})\n"
            f"  implied strain noise std = {strain_std:.4e}  "
            f"(sqrt(2*(1-rho(h)))*sigma/h)"
        )

    def apply_denoising(self, method="none", **method_kwargs):
        """Update self.u_samples for training.

        'none'      - first repetition
        'averaging' - mean across R repetitions
        """
        if method == "none":
            self.u_samples = self.u_samples_repeated[:, 0, :].clone()
        elif method == "averaging":
            self.u_samples = torch.mean(self.u_samples_repeated, dim=1)
        else:
            raise ValueError(f"Unknown denoising method: {method}")

    def store_samples(self, output_dir):
        """Save samples, smoothed displacements, and measurement model settings."""
        super().store_samples(output_dir)
        output_dir = Path(output_dir)

        torch.save(self.u_samples_clean, output_dir / "u_samples_clean.pt")
        torch.save(torch.tensor(self.sigma_noise), output_dir / "sigma_noise.pt")
        torch.save(self.u_samples_smoothed, output_dir / "u_samples_smoothed.pt")
        if self.R_repetitions > 1:
            torch.save(self.u_samples_repeated, output_dir / "u_samples_repeated.pt")

        # Save gain samples alongside params.npy when gain was applied.
        if float(self.gain_samples.abs().max()) > 0.0:
            torch.save(self.gain_samples, output_dir / "gain_samples.pt")

        settings = {
            "smoothing_kernel": self.smoothing_kernel,
            "smoothing_length": self.smoothing_length,
            "noise_kind": self.noise_kind,
            "noise_width": self.noise_width,
            "gain_std": self.gain_std,
            "corr_kernel": self.corr_kernel,
            "corr_length": self.corr_length,
            "sigma_noise": self.sigma_noise,
            "noise_pct": self._noise_pct,
            "R_repetitions": self.R_repetitions,
            "clamp_noise_at_fixed_end": self.clamp_noise_at_fixed_end,
        }
        with open(output_dir / "measurement_model.json", "w") as f:
            json.dump(settings, f, indent=2)
