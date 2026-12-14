"""
train_log_prior.py (2026-11-23). EXPLORATORY, NOT A GATE RESULT.
A LAUNCHER in front of train/launch_whitened_data_term.py (-> x48 or x44 -> trainer.py). It adds ONE thing to a run of the x54
launcher: the saturating log prior on the stiffness field of clfm/problems/log_stiffness_prior.py, as a term of the residual. It is the twin of
train_tv_prior.py (total variation) and shares no file with it: neither that launcher, stiffness_priors.py nor any pb56 job file is touched.
The prior is put on the loss class FIRST; the x54 launcher then puts the whitened data term on top and, with --tau_trac > 0, the traction class.
Class order: traction > whitened data term > log prior > the trainer's loss.
Options of its own (every other argument is passed on to the x54 launcher unchanged):
  --pb56log_lam L      L x integral over the coupon of (sigma^2 / 2) log(1 + |grad E|^2 / sigma^2) dA, per coupon, batch mean (default 0 = nothing)
  --pb56log_sigma S    sigma (default 0.7)
  --pb56log_nq NX NY   stratified random quadrature points per coupon and call (default 24 8)
Refused together with any --pb56_ or --x56_ option (no total variation in these runs), --trac_random and --floor_noise.
With --pb56log_lam 0 this launcher does exactly what launch_whitened_data_term.py does. pb56log_options_<run_tag>.json is written to --result_dir.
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
ap.add_argument("--pb56log_lam", type=float, default=0.0)
ap.add_argument("--pb56log_sigma", type=float, default=0.7)
ap.add_argument("--pb56log_nq", type=int, nargs=2, default=[24, 8])
mine, rest = ap.parse_known_args()


def opt(name, default=None):
    val = default
    for i, t in enumerate(rest):
        if t == name and i + 1 < len(rest):
            val = rest[i + 1]
        elif t.startswith(name + "="):
            val = t.split("=", 1)[1]
    return val


active = mine.pb56log_lam > 0
if not NEXT.exists():
    raise SystemExit(f"STOP: {NEXT} missing")
if mine.pb56log_lam < 0 or not mine.pb56log_sigma > 0 or min(mine.pb56log_nq) < 1:
    raise SystemExit("STOP: --pb56log_lam must be >= 0, --pb56log_sigma > 0 and --pb56log_nq two integers >= 1")
if any(t.startswith("--x56_") or t.startswith("--pb56_") for t in rest):
    raise SystemExit("STOP: --x56_ / --pb56_ options are not accepted by this launcher (the log prior is run without total variation)")
if active:
    if int(opt("--trac_random", 0)) > 0 or opt("--floor_noise") is not None:
        raise SystemExit("STOP: the pb56log prior with --trac_random or --floor_noise (untested)")
    if "clfm.problems.pointwise_traction_loss" in sys.modules:
        raise SystemExit("STOP: the traction loss was imported before the prior was added")
    import clfm.problems.flat_plate_prior_loss as M  # noqa: E402
    from clfm.problems.log_stiffness_prior import make_pb56log  # noqa: E402
    M.DICPlaneStressLossX32Flat = make_pb56log(M.DICPlaneStressLossX32Flat, lam=mine.pb56log_lam, sigma=mine.pb56log_sigma, nq=tuple(mine.pb56log_nq))
print(f"[pb56log] saturating log prior on E {'ON' if active else 'off (= the x54 launcher)'}: lam={mine.pb56log_lam:g} sigma={mine.pb56log_sigma:g} "
      f"nq={mine.pb56log_nq[0]}x{mine.pb56log_nq[1]}; tau_trac {opt('--tau_trac', '0')}; whitened {opt('--x54_whiten', 'no')}; next launcher {NEXT.name}", flush=True)
rd, tag = opt("--result_dir"), opt("--run_tag", "")
if rd:
    Path(rd).mkdir(parents=True, exist_ok=True)
    with open(Path(rd) / f"pb56log_options_{tag}.json", "w") as fh:
        json.dump(dict(vars(mine), active=active, argv_passed_on=rest), fh, indent=1)
sys.argv = [str(NEXT)] + rest
runpy.run_path(str(NEXT), run_name="__main__")
