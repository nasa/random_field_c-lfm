"""
train_tv_prior.py (2026-11-23). EXPLORATORY, NOT A GATE RESULT.
A LAUNCHER in front of train/launch_whitened_data_term.py (-> x48 or x44 -> trainer.py). It adds ONE thing to a run of the x54
launcher: the smoothed total variation of the stiffness field from clfm/problems/stiffness_priors.py (make_x56, unchanged), as a term of the residual.
Why a new launcher: train_dic_2d_x56.py refuses --tau_trac > 0, so the x56 priors could not be used with the pointwise pull at the 10 stations
(the model of x47_exy_p256_st10 / x57_exy_white / x54r_exy_white). Here the prior is put on the loss class FIRST; the x54 launcher then puts the
whitened data term on top of it and, with --tau_trac > 0, imports the traction class, which is built on that. The x54 launcher itself checks
that the traction class is built on the whitened class. Class order: traction > whitened data term > x56 prior > the trainer's loss.
Options of its own (every other argument is passed on to the x54 launcher unchanged):
  --pb56_lamtv L     L x integral over the coupon of ( sqrt(|grad E|^2 + eps^2) - eps ) dA, per coupon, batch mean (default 0 = nothing added)
  --pb56_tveps E     eps (default 0.01)
  --pb56_nq NX NY    stratified random quadrature points per coupon and call (default 24 8)
  --pb56_monitor     log J_tv, J_h1, J_ey also when the weight is 0 (nothing is added to the loss; one more decode and extra random numbers)
With --pb56_lamtv 0 and no --pb56_monitor this launcher does exactly what launch_whitened_data_term.py does.
pb56_options_<run_tag>.json is written to --result_dir. No existing file is edited.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
NEXT = Path(__file__).resolve().parent / "launch_whitened_data_term.py"

ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
ap.add_argument("--pb56_lamtv", type=float, default=0.0)
ap.add_argument("--pb56_tveps", type=float, default=0.01)
ap.add_argument("--pb56_nq", type=int, nargs=2, default=[24, 8])
ap.add_argument("--pb56_monitor", action="store_true")
mine, rest = ap.parse_known_args()


def opt(name, default=None):
    val = default
    for i, t in enumerate(rest):
        if t == name and i + 1 < len(rest):
            val = rest[i + 1]
        elif t.startswith(name + "="):
            val = t.split("=", 1)[1]
    return val


active = mine.pb56_lamtv > 0
if not NEXT.exists():
    raise SystemExit(f"STOP: {NEXT} missing")
if mine.pb56_lamtv < 0 or not mine.pb56_tveps > 0 or min(mine.pb56_nq) < 1:
    raise SystemExit("STOP: --pb56_lamtv must be >= 0, --pb56_tveps > 0 and --pb56_nq two integers >= 1")
if any(t.startswith("--x56_") for t in rest):
    raise SystemExit("STOP: --x56_ options are not passed through this launcher (use --pb56_lamtv)")
if active or mine.pb56_monitor:
    if int(opt("--trac_random", 0)) > 0 or opt("--floor_noise") is not None:
        raise SystemExit("STOP: the pb56 prior with --trac_random or --floor_noise (untested)")
    if "clfm.problems.pointwise_traction_loss" in sys.modules:
        raise SystemExit("STOP: the traction loss was imported before the prior was added")
    import clfm.problems.flat_plate_prior_loss as M  # noqa: E402
    from clfm.problems.stiffness_priors import make_x56  # noqa: E402
    M.DICPlaneStressLossX32Flat = make_x56(M.DICPlaneStressLossX32Flat, lam_tv=mine.pb56_lamtv, tv_eps=mine.pb56_tveps, lam_h1=0.0, lam_ey=0.0,
                                           nq=tuple(mine.pb56_nq), monitor=mine.pb56_monitor)
print(f"[pb56] total-variation prior on E {'ON' if active else ('off, monitored' if mine.pb56_monitor else 'off (= the x54 launcher)')}: lamtv={mine.pb56_lamtv:g} "
      f"(eps {mine.pb56_tveps:g}) nq={mine.pb56_nq[0]}x{mine.pb56_nq[1]}; tau_trac {opt('--tau_trac', '0')}; whitened {opt('--x54_whiten', 'no')}; next launcher {NEXT.name}", flush=True)
rd, tag = opt("--result_dir"), opt("--run_tag", "")
if rd:
    Path(rd).mkdir(parents=True, exist_ok=True)
    with open(Path(rd) / f"pb56_options_{tag}.json", "w") as fh:
        json.dump(dict(vars(mine), active=active, argv_passed_on=rest), fh, indent=1)
sys.argv = [str(NEXT)] + rest
runpy.run_path(str(NEXT), run_name="__main__")
