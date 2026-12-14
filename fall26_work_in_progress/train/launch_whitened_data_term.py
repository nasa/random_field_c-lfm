"""
launch_whitened_data_term.py (2026-11-20). EXPLORATORY, NOT A GATE RESULT.
The launcher of an existing run, run unchanged with every option of its command, and ONE change: the data term. The existing launcher is
train/launch_section_and_edge_terms.py when the command has --x48_ options (it runs launch_kl_ramp_and_traction.py), otherwise launch_kl_ramp_and_traction.py.
  --x54_whiten NPZ   the whitened data term (clfm/problems/whitened_data_term.py; covariance file written by fit_noise_covariance.py) replaces the sum
                     over strain stencils. --samples_dir must be a folder whose noise variances come from the no-load traces
                     (written by set_noise_levels_real.py or set_noise_levels_test_problem.py; the launcher refuses any other folder).
  --x54_model NAME   model in the file (default matern: white + Matern-5/2 per component + 11 drift modes; pure quadratic).
Without --x54_whiten this launcher does exactly what that launcher does.
The physics terms, the model, the optimiser and the logging are untouched. With --tau_trac > 0 the loss is the x33 traction class on top of
the whitened class (verified here before the trainer starts); with --x48_ options the x48 terms are added on top of it by the x48 launcher.
Refused with --floor_noise (that floor is defined for the stencil term).
In the logs: rec_loss = the whitened term; rec_per_term, rec_xx / yy / xy, val_rpt_* = the stencil misfit of the same fields (no gradient),
for comparison with older runs; new: chi2_per_dof, rec_white_per_dof, dof. x54_options_<run_tag>.json is written to --result_dir.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
ap.add_argument("--x54_whiten", default=None)
ap.add_argument("--x54_model", default="matern")
mine, rest = ap.parse_known_args()
NEXT = Path(__file__).resolve().parent / ("launch_section_and_edge_terms.py" if any(t.startswith("--x48_") for t in rest) else "launch_kl_ramp_and_traction.py")


def opt(name, default=None):
    """Value of `--name V` or `--name=V` in the arguments passed on (last one wins)."""
    val = default
    for i, t in enumerate(rest):
        if t == name and i + 1 < len(rest):
            val = rest[i + 1]
        elif t.startswith(name + "="):
            val = t.split("=", 1)[1]
    return val


if not NEXT.exists():
    raise SystemExit(f"STOP: {NEXT} missing")
info = None
if mine.x54_whiten:
    import numpy as np  # noqa: E402
    if opt("--floor_noise") is not None:
        raise SystemExit("STOP: --x54_whiten with --floor_noise (the noise floor is defined for the stencil data term)")
    if not Path(mine.x54_whiten).is_file():
        raise SystemExit(f"STOP: {mine.x54_whiten} missing")
    sd = opt("--samples_dir"); mk = Path(str(sd)) / "x53_levels.json"
    if sd is None or not mk.is_file():
        raise SystemExit(f"STOP: --x54_whiten needs a --samples_dir levelled from the no-load traces (no {mk})")
    lev = json.loads(mk.read_text()); z = np.load(mine.x54_whiten, allow_pickle=False)
    if str(lev.get("noise_md5")) != str(z["source_md5"]):
        raise SystemExit(f"STOP: {sd} was levelled from another trace file than {mine.x54_whiten} was fitted on")
    if mine.x54_model not in [str(k) for k in z["models"]]:
        raise SystemExit(f"STOP: no model '{mine.x54_model}' in {mine.x54_whiten}; it has {[str(k) for k in z['models']]}")
    if "clfm.problems.pointwise_traction_loss" in sys.modules:
        raise SystemExit("STOP: the traction loss was imported before the data term was swapped")
    import clfm.problems.flat_plate_prior_loss as M  # noqa: E402
    from clfm.problems.whitened_data_term import make_x53  # noqa: E402
    W = make_x53(M.DICPlaneStressLossX32Flat, mine.x54_whiten, mine.x54_model)
    M.DICPlaneStressLossX32Flat = W
    top = W
    if float(opt("--tau_trac", 0.0)) > 0:                       # the x44 launcher will use this class; import it now so that it is built on W
        from clfm.problems.pointwise_traction_loss import DICPlaneStressLossX33Trac as top  # noqa: E402
        if not issubclass(top, W):
            raise SystemExit("STOP: the traction loss is not built on the whitened data term")
    info = dict(level_median=float(z["level_median"]), noise_md5=str(z["source_md5"]), source=lev.get("source"), classes=[c.__name__ for c in top.__mro__[:4]])
    print(f"[x54] whitened data term ON: model {mine.x54_model!r} from {mine.x54_whiten}; loss classes: {' > '.join(info['classes'])}; next launcher {NEXT.name}", flush=True)
else:
    print(f"[x54] whitened data term off (= {NEXT.name})", flush=True)
rd, tag = opt("--result_dir"), opt("--run_tag", "")
if rd:
    Path(rd).mkdir(parents=True, exist_ok=True)
    with open(Path(rd) / f"x54_options_{tag}.json", "w") as fh:
        json.dump(dict(vars(mine), levels=info, argv_passed_on=rest), fh, indent=1)
sys.argv = [str(NEXT)] + rest
runpy.run_path(str(NEXT), run_name="__main__")
