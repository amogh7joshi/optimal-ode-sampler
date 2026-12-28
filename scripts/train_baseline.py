"""Train a learned baseline with its official code and write its control (see src/learned_baselines.py).

python scripts/train_baseline.py --model toy_moons_diffusion --method gits --nfe 4 --seed 123 --out results/experiments/NAME/gits.ctl.json

Tableau methods write a, B, s (read off the official sampler) and the official-vs-read-off check; AMED writes a pointer
to its trained predictor. Official code state (checkpoints, logs) goes to OUT with suffix .work. --steps caps the
official iteration budget (smoke runs).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones
import learned_baselines

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=backbones.BACKBONES, required=True)
    ap.add_argument("--method", choices=learned_baselines.METHODS, required=True)
    ap.add_argument("--nfe", type=int, required=True)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--steps", type=int, help="cap on training iterations; default the official budget")
    ap.add_argument("--ld3-sigma-range", type=float, nargs=2, metavar=("MIN", "MAX"), help="ld3 only: EDM sigma range of its time grid (default: the backbone's grid ends); --steps 0 = untrained initial grid")
    ap.add_argument("--ld3-init", choices=("logsnr", "uniform_t"), help="ld3 only: initial grid, official uniform logSNR (default) or uniform flow time")
    ap.add_argument("--ld3-teacher-edm", action="store_true", help="ld3 only: UniPC-20 teacher on the official EDM range 80 -> 0.002 whatever the student's range")
    ap.add_argument("--method-version", help="recorded in the control")
    ap.add_argument("--out", required=True, help="control JSON to write")
    args = ap.parse_args()
    options = dict(sigma_range=tuple(args.ld3_sigma_range)) if args.ld3_sigma_range else {}
    if args.ld3_init:
        options["init_grid"] = args.ld3_init
    if args.ld3_teacher_edm:
        options["teacher_edm"] = True
    if args.method_version:
        options["method_version"] = args.method_version
    control = learned_baselines.train(backbones.load(args.model), args.method, args.nfe, args.seed, args.steps, Path(args.out), options)
    learned_baselines.save(Path(args.out), control)
    print(args.out, {k: control[k] for k in ("method", "nfe", "equivalence", "raw_net_equivalence") if k in control})
