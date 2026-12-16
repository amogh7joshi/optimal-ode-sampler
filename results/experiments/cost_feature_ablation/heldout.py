"""Held-out costs of one control on the first n noises of the test split, for every cost of the study, so all runs share one scale.

python results/experiments/cost_feature_ablation/heldout.py --control C.json --out J.json [--n 1000]

Per feature network f in dino / inception / clip (objective.FEATURES; skipped if neither of its banks exists):
  mmd_<f>_<target>     unbiased cubic-kernel MMD^2 of the samples' features against bank target (reference = teacher bank,
                       data = real ImageNet images), fp64; mmd_dino_reference is the common objective (A1).
  energy_<f>_<target>  unbiased energy distance, same features and bank (objective.energy).
  feat_paired_<f>      mean |phi(sample) - phi(teacher sample of the same noise)|^2.
mse: paired latent MSE to the teacher sample (mean over elements, as shooting.split_mse).
Backbone defaults as in training (TF32 as backbones.load). Run from the repo root.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

import backbones  # noqa: E402
import control_spaces  # noqa: E402
import objective  # noqa: E402
import shooting  # noqa: E402
import velocity_form  # noqa: E402

FEATURE_NETS = ("dino", "inception", "clip")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    start = time.time()
    meta = json.loads(Path(args.control).read_text())
    backbone = backbones.load(meta["model"])
    vf = control_spaces.load(args.control, backbone.device)[0]
    data = {k: None if v is None else v[:args.n] for k, v in backbone.split(args.split).items()}
    noise = data["noise"].split(backbone.sample_batch)
    labels = [None] * len(noise) if data["label"] is None else data["label"].split(backbone.sample_batch)
    with torch.no_grad():
        x = torch.cat([velocity_form.generate(backbone, vf, z, y) for z, y in zip(noise, labels)])
    out = dict(control=args.control, model=meta["model"], split=args.split, n=len(x),
               mse=float((x.double() - data["ref"].double()).square().mean()))
    for f in FEATURE_NETS:
        banks = {t: backbone.data / shooting.bank_file(f, t) for t in shooting.TARGETS}
        banks = {t: p for t, p in banks.items() if p.exists()}
        if not banks:
            continue
        cost = backbone.cost(f)
        phi, phi_ref = (cost.features(backbone, v).double() for v in (x, data["ref"]))
        out[f"feat_paired_{f}"] = float((phi - phi_ref).square().sum(1).mean())
        for t, p in banks.items():
            bank = torch.load(p).to(backbone.device).double()
            out[f"mmd_{f}_{t}"] = float(objective.mmd2(phi, bank))
            out[f"energy_{f}_{t}"] = float(objective.energy(phi, bank))
        del cost
        torch.cuda.empty_cache()
    out["seconds"] = round(time.time() - start)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
