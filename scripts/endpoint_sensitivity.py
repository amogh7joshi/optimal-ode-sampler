"""Endpoint sensitivity dJ/dt_N and dJ/dsigma_N of the held-out MMD objective at a control's terminal level (src/endpoint.py).

python scripts/endpoint_sensitivity.py --model edm2 --control results/experiments/NAME/A2_N4_s123.json --n 256 --out J.json
python scripts/endpoint_sensitivity.py --model toy_moons_flow --control C.json --n 256 --fd 0.1,0.01,0.001 --out J.json

J = the training objective (features, kernel, bank) on the first n test noises, fp32 networks with TF32 off, fp64 kernel sums.
Reported per direction (S2 = the S2_full_history coordinate, the one the free arm moves; row_unchanged and row_scaled as in
final_ours/edm2/sigmaN shadow()): dJ/dsigma_N, dJ/dt_N, dJ/dlog sigma_N and the Eq. 28 identity -<p_N, dX_N/dt_N>.
--fd adds central finite differences of J along S2 in log sigma_N at the given steps.
--batch-size B (default off) adds "batch": dJ/dt_N of the S2 direction on each disjoint batch of B of the same n samples (J_b = the objective
on that batch vs the bank), their mean, std (ddof = 1) and SE = std / sqrt(k).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones
from provenance import stamp
import endpoint

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=backbones.BACKBONES, required=True)
    ap.add_argument("--control", required=True, help="S1 / S2 control from train.py, or a tableau control (a, B[, s | tau])")
    ap.add_argument("--n", type=int, default=256, help="first n noises of the split")
    ap.add_argument("--split", default="test")
    ap.add_argument("--chunk", type=int, default=16, help="samples per backward chunk")
    ap.add_argument("--fd", default="", help="comma-separated log-sigma steps for finite differences (empty: none)")
    ap.add_argument("--batch-size", type=int, default=0, help="also dJ/dt_N (S2) on each disjoint batch of this many of the n samples: per-batch values, mean, std, SE (0 = off)")
    ap.add_argument("--out", required=True, help="result JSON to write")
    args = ap.parse_args()
    start, saved = time.time(), json.loads(Path(args.control).read_text())
    steps = tuple(float(h) for h in args.fd.split(",") if h)
    result = dict(model=args.model, control=args.control, **endpoint.sensitivity(backbones.load(args.model), saved, args.n, args.chunk, steps, args.split, args.batch_size))
    result["seconds"] = round(time.time() - start)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stamp(result), indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("dJ_da", "dJ_dB_N_row")}))
