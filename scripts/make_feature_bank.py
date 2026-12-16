"""Teacher bank of a pixel EDM backbone in another feature network: data/training/<model>/bank_<features>.pt.

python scripts/make_feature_bank.py --model cifar10 --features vgg16
python scripts/make_feature_bank.py --model edm2 --features inception   # latent backbone: refs are latents (key "ref"), decoded by the backbone

The bank images are the historical teacher samples behind data/training/<model>/bank.pt (2000 EDM Heun-500 samples, REFS).
Provenance check first: their DINOv2 features (src/objective.Features, as in training) must reproduce bank.pt; the max abs
difference is printed and written to bank_<features>.json; exit 1 above 1e-3.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import objective  # noqa: E402
from provenance import stamp  # noqa: E402

REFS = dict(cifar10="results/experiments/edm_cifar/refs/bank.pt", ffhq="results/experiments/edm_ffhq_afhq/refs/ffhq/bank.pt",
            afhqv2="results/experiments/edm_ffhq_afhq/refs/afhqv2/bank.pt")
LATENT = dict(edm2="results/experiments/edm2_img512/refs_ours/bank.pt")  # sit: no saved latents / images behind its bank.pt
DECODES = dict(float=lambda bb, z: bb.images(z), floor=lambda bb, z: bb.pixels(z).float() / 255,
               round=lambda bb, z: (bb.images(z) * 255).round() / 255)


@torch.no_grad()
def feats(net, bb, ref: torch.Tensor, decode=None) -> torch.Tensor:
    decode = decode or (lambda bb, z: bb.images(z))
    return torch.cat([net(decode(bb, c.cuda())) for c in ref.split(100 if decode is None or bb.__class__ is backbones.PixelEdm else 16)]).cpu()


def main_latent(args):
    """Latent backbones: decode the saved teacher latents; the decode (float / uint8 floor / uint8 round) that reproduces bank.pt is used."""
    bb = backbones.load(args.model)
    src = LATENT[args.model]
    ref = torch.load(ROOT / src)["ref"].float()
    bank_path = ROOT / "data" / "training" / args.model / "bank.pt"
    dino, target, diffs = objective.Features(), torch.load(bank_path), {}
    for name, dec in DECODES.items():
        diffs[name] = float((feats(dino, bb, ref, dec) - target).abs().max())
        print(f"provenance: DINOv2 of {src} decoded '{name}' vs {bank_path}: max abs diff {diffs[name]:.2e}", flush=True)
    best = min(diffs, key=diffs.get)
    out = ROOT / "data" / "training" / args.model / f"bank_{args.features}.pt"
    meta = dict(model=args.model, features=args.features, source=src, decode=best, n=len(ref), dino_bank_max_abs_diff=diffs[best], all_decodes=diffs)
    out.with_suffix(".json").write_text(json.dumps(stamp(meta), indent=1))
    if diffs[best] > 1e-3:
        sys.exit("bank latents do not reproduce bank.pt")
    bank = feats(objective.FEATURES[args.features](), bb, ref, DECODES[best])
    torch.save(bank, out)
    print(out, tuple(bank.shape), "decode", best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=[*REFS, *LATENT, "sit"], required=True)
    ap.add_argument("--features", choices=[f for f in objective.FEATURES if f != "dino"], required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True  # as backbones.load for image backbones
    if args.model == "sit":
        sys.exit("sit: no saved latents or images behind data/training/sit/bank.pt (only features), regeneration is not bit-exact; not made")
    if args.model in LATENT:
        sys.exit(main_latent(args))
    bb = backbones.PixelEdm.__new__(backbones.PixelEdm)  # images() only: no network load
    ref = torch.load(ROOT / REFS[args.model])["ref"].float()
    bank_path = ROOT / "data" / "training" / args.model / "bank.pt"
    diff = float((feats(objective.Features(), bb, ref) - torch.load(bank_path)).abs().max())
    print(f"provenance: DINOv2 of {REFS[args.model]} vs {bank_path}: max abs diff {diff:.2e}", flush=True)
    out = ROOT / "data" / "training" / args.model / f"bank_{args.features}.pt"
    meta = dict(model=args.model, features=args.features, source=REFS[args.model], n=len(ref), dino_bank_max_abs_diff=diff)
    out.with_suffix(".json").write_text(json.dumps(stamp(meta), indent=1))
    if diff > 1e-3:
        sys.exit("bank images do not reproduce bank.pt")
    bank = feats(objective.FEATURES[args.features](), bb, ref)
    torch.save(bank, out)
    print(out, tuple(bank.shape))
