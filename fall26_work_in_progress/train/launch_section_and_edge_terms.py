"""
launch_section_and_edge_terms.py (2026-11-18). EXPLORATORY, NOT A GATE RESULT.
A LAUNCHER in front of train/launch_kl_ramp_and_traction.py (which runs train/trainer.py). It takes five
options of its own, swaps the loss class the x32 trainer imports for clfm/problems/section_and_edge_terms.py's subclass when any of them is set,
and passes every other argument on unchanged:
  --x48_nsec S --x48_tausec T   width-mean sigma_xx = 1 at S fixed stations, tolerance T per station (needs --tau_section 1e6)
  --x48_nedge N                 free-edge term with N random points per edge instead of 20 (the edge term is on when --tau_edge is small)
  --x48_lamey L [--x48_ney N]   L x sum over N random points (default 100) of (dE/dy-hat)^2
With none of them this launcher does exactly what launch_kl_ramp_and_traction.py does (e.g. the pointwise-traction runs with --tau_trac).
The x48 loss options are refused together with --tau_trac > 0, --trac_random and --floor_noise (untested combinations).
x48_options_<run_tag>.json is written to --result_dir.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
NEXT = Path(__file__).resolve().parent / "launch_kl_ramp_and_traction.py"

ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
ap.add_argument("--x48_nsec", type=int, default=0)
ap.add_argument("--x48_tausec", type=float, default=0.0)
ap.add_argument("--x48_nedge", type=int, default=0)
ap.add_argument("--x48_lamey", type=float, default=0.0)
ap.add_argument("--x48_ney", type=int, default=100)
mine, rest = ap.parse_known_args()


def opt(name, default=None):
    """Value of `--name V` or `--name=V` in the arguments passed on (last one wins)."""
    val = default
    for i, t in enumerate(rest):
        if t == name and i + 1 < len(rest):
            val = rest[i + 1]
        elif t.startswith(name + "="):
            val = t.split("=", 1)[1]
    return val


active = mine.x48_nsec > 0 or mine.x48_nedge > 0 or mine.x48_lamey > 0
if not NEXT.exists():
    raise SystemExit(f"STOP: {NEXT} missing")
if active:
    if float(opt("--tau_trac", 0.0)) > 0 or int(opt("--trac_random", 0)) > 0 or opt("--floor_noise") is not None:
        raise SystemExit("STOP: the x48 loss options with --tau_trac > 0, --trac_random or --floor_noise (untested together)")
    import clfm.problems.flat_plate_prior_loss as M  # noqa: E402
    from clfm.problems.section_and_edge_terms import make_x48  # noqa: E402
    M.DICPlaneStressLossX32Flat = make_x48(M.DICPlaneStressLossX32Flat, n_sec=mine.x48_nsec, tau_sec=mine.x48_tausec,
                                           n_edge=mine.x48_nedge, lam_ey=mine.x48_lamey, n_ey=mine.x48_ney)
print(f"[x48] loss options {'ON' if active else 'off (= the x44 launcher)'}: nsec={mine.x48_nsec} tausec={mine.x48_tausec:g} "
      f"nedge={mine.x48_nedge} lamey={mine.x48_lamey:g} ney={mine.x48_ney}", flush=True)
rd, tag = opt("--result_dir"), opt("--run_tag", "")
if rd:
    Path(rd).mkdir(parents=True, exist_ok=True)
    with open(Path(rd) / f"x48_options_{tag}.json", "w") as fh:
        json.dump(dict(vars(mine), active=active, argv_passed_on=rest), fh, indent=1)
sys.argv = [str(NEXT)] + rest
runpy.run_path(str(NEXT), run_name="__main__")
