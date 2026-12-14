"""Fit one keyed, x52-normalized displacement/force slope using the archived sweep solvers."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
import numpy as np
from cohort import X_AXIS, Y_AXIS
from gauge import GaugeFEMU
from optical import FieldRenderedIDIC


def load_observation(file, key, method):
    with np.load(file, allow_pickle=False) as f:
        xs, ys, ids = (f[n] for n in ("xs", "ys", "keys"))
        np.testing.assert_allclose(xs, X_AXIS, rtol=0, atol=1e-7)
        np.testing.assert_allclose(ys, Y_AXIS, rtol=0, atol=1e-7)
        if ids.ndim != 1 or len(set(ids.astype(str))) != len(ids):
            raise ValueError("Coupon keys must be a one-dimensional array of unique IDs.")
        rows = np.flatnonzero(ids.astype(str) == key)
        if len(rows) != 1:
            raise KeyError(f"Coupon {key} is absent.")
        j = rows.item()
        ux, uy, masks = (f[n] for n in ("in_ux", "in_uy", "in_mask"))
        shape = (len(ids), 44, 21)
        if any(a.shape != shape for a in (ux, uy, masks)) or masks.dtype != np.bool_:
            raise ValueError("Expected (N,44,21) displacements and Boolean masks.")
        values = np.stack((ux[j],uy[j]), axis=-1).astype(float)
        mask = masks[j]
        if not mask.any() or not np.isfinite(values[mask]).all():
            raise ValueError("There must be finite displacements on valid sensors.")
        coefficients = None
        if method.startswith("femu"):
            noise = f["noise_coefficients"]
            if noise.shape != (len(ids), 2, 3):
                raise ValueError("noise_coefficients must have shape (N,2,3).")
            coefficients = noise[j].astype(float)
            if (not np.isfinite(coefficients).all() or (coefficients[:,0] <= 0).any()
                    or (np.abs(coefficients[:,1:]) >= 1).any()):
                raise ValueError("Displacement SD must be positive and AR correlations strictly inside (−1,1).")
    return xs, ys, values, mask, coefficients


def execute(source, key, method, output):
    if source.resolve() == output.resolve():
        raise ValueError("Use a separate output file.")
    xs, ys, u, valid, coeff = load_observation(source, key, method)
    info = {"coupon": key, "method": method, "valid_sensors": int(valid.sum())}
    arrays = dict(key=np.asarray(key), xs=xs, ys=ys)
    try:
        if method == "idic":
            arrays["E"], report = FieldRenderedIDIC().fit(u, valid)
            success = report["status"] == "gradient converged"
        else:
            arrays["E_adaptive"], arrays["E_fixed"], report = GaugeFEMU().fit(u, valid, coeff, method == "femu-diag")
            info["noise_coefficients"] = coeff.tolist()
            success = report["status"] == "converged"
        info.update(status=report["status"], solver=report)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
        success = False
        info.update(status="solver error", error_type=type(exc).__name__, message=str(exc))
    arrays["diagnostics"] = np.asarray(json.dumps(info, allow_nan=False))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as file:
        temp = Path(file.name)
    try:
        np.savez_compressed(temp, **arrays)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{key} {method}: {info['status']}", flush=True)
    return 0 if success else 2


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--key", required=True)
    cli.add_argument("--method", required=True, choices=("idic", "femu-ar1", "femu-diag"))
    arg = cli.parse_args()
    sys.exit(execute(arg.source, arg.key, arg.method, arg.output))
