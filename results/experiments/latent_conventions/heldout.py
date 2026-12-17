"""Held-out objective of a control (Directive B STEP 3): training MMD (backbone.cost() features and kernel vs the teacher bank,
fp64 kernel sums) and paired latent MSE on the first n = 1000 test noises; any control evaluate.py can sample (space,
tableau with s / afs). python heldout.py --model edm2 --control C.json --out H.json"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import backbones  # noqa: E402
import shooting  # noqa: E402
from evaluate import sampler  # noqa: E402
from provenance import stamp  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    backbone = backbones.load(args.model)
    sample, nfe = sampler(backbone, args.control, None, None)
    data = {k: (v[:args.n] if v is not None else None) for k, v in backbone.split("test").items()}
    cost, bank = backbone.cost(), torch.load(backbone.data / "bank.pt").to(backbone.device)
    with torch.no_grad():
        out = dict(model=args.model, control=args.control, nfe=nfe, n=args.n, split=f"test[:{args.n}]",
                   heldout_mmd=shooting.split_cost(backbone, cost, bank, sample, data), heldout_mse=shooting.split_mse(backbone, sample, data))
    Path(args.out).write_text(json.dumps(stamp(dict(out, plain_name="held-out objective", registry_row="none")), indent=1))
    print(json.dumps(out))
