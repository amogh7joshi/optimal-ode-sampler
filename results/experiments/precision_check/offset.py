"""Precision offset of the training cost at a fixed trained control (no training): held-out MMD (test[:1000]) with the bf16 autocast
applied to none / the sampler network / the VAE decode / the DINOv2 features / all of them, against the same bank. The old path
(EDM2 fp16 U-Net or SiT fp32, TF32) is 'none'. python offset.py --model edm2 --control C.json --out O.json"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import backbones  # noqa: E402
import objective  # noqa: E402
from evaluate import sampler  # noqa: E402
from provenance import stamp  # noqa: E402


def amp(fn, on):
    def call(*a):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on):
            return fn(*a).float()
    return call


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("model", "control", "out"):
        ap.add_argument("--" + k, required=True)
    args = ap.parse_args()
    b = backbones.load(args.model, fast=False)
    sample, _ = sampler(b, args.control, None, None)
    d, bank = b.split("test"), torch.load(b.data / "bank.pt").cuda().double()
    net, raw_denoise, out = objective.Features(), b.denoise, {}
    fp16 = [m for v in vars(b).values() if isinstance(v, torch.nn.Module) for m in v.modules() if getattr(m, "use_fp16", False)]
    with torch.no_grad():
        for which in ("none", "network", "decode", "features", "all"):
            on = lambda part: which in (part, "all")  # noqa: E731
            for m in fp16:
                m.use_fp16 = not on("network")  # the bf16 path replaces EDM2's own fp16
            b.denoise = amp(raw_denoise, on("network"))
            images, feats = amp(b.images, on("decode")), amp(net, on("features"))
            f = torch.cat([feats(images(c)) for i in range(0, 1000, 20) for c in sample(d["noise"][i:i + 20], d["label"][i:i + 20]).split(4)]).double()
            base = f if which == "none" else base
            out[which] = dict(mmd=float(objective.mmd2(f, bank)), mean_feature_shift=float((f.mean(0) - base.mean(0)).norm()),
                              per_sample_feature_rms=float((f - base).square().sum(1).mean().sqrt()))
            print(which, out[which], flush=True)
    Path(args.out).write_text(json.dumps(stamp(dict(model=args.model, control=args.control, offsets=out)), indent=1))
