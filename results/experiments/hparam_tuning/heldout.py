"""Held-out MMD of a control on the 1,000 test noises (never used in training), fp64 kernel sums:
  heldout_mmd      against the default training bank (bank.pt, 2,000), the number of the earlier experiments;
  heldout_mmd_new  against bank_heldout.pt, teacher samples that no run trains on (SiT; the selection measure, fair across bank sizes).
python results/experiments/hparam_tuning/heldout.py --model sit --control C.json [C2.json ...] --out DIR   -> DIR/<control stem>.json"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import backbones  # noqa: E402
from evaluate import sampler  # noqa: E402
from provenance import stamp  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--control", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    backbone = backbones.load(args.model, fast=False)  # the precise path, as the earlier held-out numbers
    data, cost = backbone.split("test"), backbone.cost()
    banks = dict(heldout_mmd="bank.pt", heldout_mmd_new="bank_heldout.pt")
    banks = {k: torch.load(backbone.data / f).to(backbone.device).double() for k, f in banks.items() if (backbone.data / f).exists()}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for control in args.control:
        sample, nfe = sampler(backbone, control, None, None)
        with torch.no_grad():
            noise = data["noise"].split(backbone.sample_batch)
            batches = zip(noise, [None] * len(noise) if data["label"] is None else data["label"].split(backbone.sample_batch))
            f = cost.features(backbone, torch.cat([sample(z, y) for z, y in batches])).double()
            out = dict(model=args.model, control=control, nfe=nfe, n=len(f), split="test", **{k: float(cost.mmd(f, b)) for k, b in banks.items()})
        (Path(args.out) / f"{Path(control).stem}.json").write_text(json.dumps(stamp(dict(out, plain_name="held-out objective", registry_row="none")), indent=1))
        print(json.dumps(out), flush=True)
