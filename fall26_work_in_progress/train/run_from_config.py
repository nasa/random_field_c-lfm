"""
Start a training run from one configuration file.

    python train/run_from_config.py configs/real_coupons_exy.json
    python train/run_from_config.py configs/real_coupons_exy.json --print
    python train/run_from_config.py configs/test_problem_exy.json --epochs 1 --run_tag trial --result_dir results/trial
    python train/run_from_config.py configs/real_coupons_exy.json --without x54_whiten --without x54_model

A configuration file holds the entry script and the full list of arguments of a run ("arguments"). Any option given after the file
name replaces the option of the same name in that list; --without NAME removes an option; --print shows the command and stops.
The command is run from the headline/ folder, whatever the current folder is.
"""
import json
import os
import sys
from pathlib import Path


def groups(tokens):
    """Split an argument list into options: each group starts at a token beginning with '--' and holds its values."""
    out = []
    for t in tokens:
        if t.startswith("--") or not out:
            out.append([t])
        else:
            out[-1].append(t)
    return out


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: python train/run_from_config.py CONFIG.json [--print] [--without NAME ...] [--option value ... to override]")
        print(__doc__)
        return 0
    cfg_path = Path(argv[0]).resolve()
    rest = argv[1:]
    show = "--print" in rest
    rest = [t for t in rest if t != "--print"]
    without = set()
    kept = []
    i = 0
    while i < len(rest):
        if rest[i] == "--without":
            if i + 1 >= len(rest):
                sys.exit("STOP: --without needs the name of an option")
            without.add("--" + rest[i + 1].lstrip("-"))
            i += 2
        else:
            kept.append(rest[i])
            i += 1
    if kept and not kept[0].startswith("--"):
        sys.exit(f"STOP: expected an option starting with '--', got {kept[0]!r}")
    cfg = json.loads(cfg_path.read_text())
    over = groups(kept)
    names = {g[0] for g in over} | without
    args = [g for g in groups(list(cfg["arguments"])) if g[0] not in names] + over
    missing = [n for n in without if n not in {g[0] for g in groups(list(cfg["arguments"]))}]
    if missing:
        sys.exit(f"STOP: --without names an option that the configuration does not have: {missing}")
    head = Path(__file__).resolve().parent.parent
    cmd = [sys.executable, "-W", "ignore", cfg["entry_script"]] + [t for g in args for t in g]
    print(f"configuration: {cfg_path.name} ({cfg.get('description', '')})")
    print("folder:", head)
    print("command:", " ".join(cmd), flush=True)
    if show:
        return 0
    os.chdir(head)
    for need in ("data", "results"):
        if not Path(need).exists():
            sys.exit(f"STOP: {head / need} not found. Link or copy the {need} folder into headline/ first (see README.md).")
    flat = [t for g in args for t in g]
    result_dir = Path(flat[flat.index("--result_dir") + 1]) if "--result_dir" in flat else None
    run_tag = flat[flat.index("--run_tag") + 1] if "--run_tag" in flat else None
    if result_dir is not None and run_tag and result_dir.is_dir() and any(d.name.endswith("-" + run_tag) for d in result_dir.iterdir()):
        sys.exit(f"STOP: a run with tag {run_tag} already exists in {result_dir}. To train again without touching it, "
                 f"add  --run_tag <new name>  or  --result_dir <new folder>.")
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
