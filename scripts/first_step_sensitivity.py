"""Sensitivity of the training cost to the first stage of a trained (no-AFS) tableau control.

python scripts/first_step_sensitivity.py --model cifar10 --control CONTROL.json --out OUT.json

The first denoiser output is replaced by D0(lam) = lam * D_net(u0, a0) + (1 - lam) * D_afs(u0, a0) (tableau.afs_denoise), so
lam = 1 is the trained sampler and lam = 0 its first stage made analytical (the velocity scale moves from the network's to the
AFS one). Reports J(1), dJ/dlam at lam = 1 (autograd, two-pass through the MMD) and central differences at lam = 1 +- h,
h in 0.01 / 0.02 / 0.05 / 0.1, all with TF32 off;
J = the training MMD (backbone.cost(), bank.pt) of the val + test splits (1256 samples), everything else held at the control.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import tableau  # noqa: E402
from provenance import stamp  # noqa: E402


def sampler(bb, a, B, lam):
    def run(z):
        calls = []

        def denoise(u, s):
            d = bb.denoise(u, s, None)
            if not calls:
                d = lam * d + (1 - lam) * tableau.afs_denoise(u, s)
            calls.append(1)
            return d
        return bb.sample_from(tableau.rollout(denoise, z, a, B), a[-1])
    return run


def cost_at(bb, cost, bank, a, B, noise, lam: float) -> float:
    with torch.no_grad():
        f = torch.cat([cost.features(bb, sampler(bb, a, B, torch.tensor(lam, device="cuda"))(z)) for z in noise.split(125)])
        return float(cost.mmd(f.double(), bank))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    bb = backbones.load(args.model)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # full fp32: the differences are ~1% of J
    a, B, meta = tableau.load(args.control)
    assert not meta.get("afs"), "needs a no-AFS control"
    cost, bank = bb.cost(), torch.load(bb.data / "bank.pt").cuda().double()
    noise = torch.cat([bb.split("val")["noise"], bb.split("test")["noise"]])
    lam = torch.tensor(1.0, device="cuda", requires_grad=True)
    with torch.no_grad():
        f = torch.cat([cost.features(bb, sampler(bb, a, B, lam.detach())(z)) for z in noise.split(125)]).double()
    f.requires_grad_(True)
    J = cost.mmd(f, bank)
    (g,) = torch.autograd.grad(J, f)
    for z, gz in zip(noise.split(64), g.split(64)):  # second pass: d/dlam of sum <features, dJ/dfeatures>
        (cost.features(bb, sampler(bb, a, B, lam)(z), grad=True).double() * gz).sum().backward()
    fd = {str(h): (cost_at(bb, cost, bank, a, B, noise, 1 + h) - cost_at(bb, cost, bank, a, B, noise, 1 - h)) / (2 * h) for h in (0.01, 0.02, 0.05, 0.1)}
    out = dict(model=args.model, control=args.control, n=len(noise), J=float(J), dJ_dlam=float(lam.grad.detach()), dlogJ_dlam=float(lam.grad.detach()) / float(J),
               central_difference=fd, J_lam0_afs=cost_at(bb, cost, bank, a, B, noise, 0.0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stamp(out), indent=1))
    print(json.dumps(out))
