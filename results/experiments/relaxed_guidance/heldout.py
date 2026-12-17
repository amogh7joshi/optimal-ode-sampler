"""Held-out objective of a control: the training cost J (backbone.cost(): DINOv2 [CLS; mean patch], cubic-kernel MMD, fp64
kernel sums) of the first n test noises (teacher data, disjoint from calib and val) against the teacher bank; fp32 nets,
TF32 off (endpoint.strict), sampled through scripts/evaluate.py's sampler() (S2 space controls and relaxed controls alike).
Same definition as src/analysis.py's heldout mmd. python heldout.py --model sit --control C.json --out H.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import backbones  # noqa: E402
import endpoint  # noqa: E402
from evaluate import sampler  # noqa: E402
from provenance import stamp  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    start, backbone = time.time(), backbones.load(args.model)
    endpoint.strict(backbone)
    sample, nfe = sampler(backbone, args.control, None, None)
    data = {k: (v[:args.n] if v is not None else None) for k, v in backbone.split("test").items()}
    b = backbone.sample_batch
    x = torch.cat([sample(data["noise"][i:i + b], None if data["label"] is None else data["label"][i:i + b]) for i in range(0, args.n, b)])
    cost = backbone.cost()
    J = float(cost.mmd(cost.features(backbone, x).double(), torch.load(backbone.data / "bank.pt").to(backbone.device).double()))
    saved = json.loads(Path(args.control).read_text())
    out = dict(model=args.model, nfe=nfe, control=args.control, n=args.n, split="test", heldout_mmd=J, method_version=saved.get("method_version"),
               seconds=round(time.time() - start), plain_name="held-out training objective", registry_row="none", definitions=__doc__)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stamp(out), indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "definitions"}))


if __name__ == "__main__":
    main()
