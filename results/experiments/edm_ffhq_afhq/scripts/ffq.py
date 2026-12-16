"""Retargets the EDM CIFAR-10 infrastructure (edm_cifar/scripts) to FFHQ-64 / AFHQv2-64 by patching module attributes; DS env var selects the dataset. CIFAR defaults stay untouched."""
import os
import sys
from pathlib import Path

import torch

F = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(F.parent / "edm_cifar/scripts"))
import edm_common as ec  # noqa: E402
import oc_edm  # noqa: E402

DS = os.environ["DS"]
RES = 64
ec.NET_PKL = F / "ckpt" / f"edm-{DS}-64x64-uncond-vp.pkl"
ec.REF_NPZ = F / "ckpt" / f"{DS}-64x64.npz"
oc_edm.CONTROLS = F / "controls" / DS
oc_edm.REFS = F / "refs" / DS
CIFAR_E = ec.E


@torch.no_grad()
def gen64(sampler_fn, net, seeds, batch=250, device="cuda"):
    out = []
    for i in range(0, len(seeds), batch):
        rnd = ec.StackedRandomGenerator(device, seeds[i:i + batch])
        x = rnd.randn([len(rnd.generators), 3, RES, RES], device=device)
        img = sampler_fn(net, x.to(torch.float32))
        out.append((img * 127.5 + 128).clip(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
    return __import__("numpy").concatenate(out)


def seed_noise64(seeds, device="cuda"):
    return ec.StackedRandomGenerator(device, seeds).randn([len(seeds), 3, RES, RES], device=device).float()


ec.gen = gen64
oc_edm.seed_noise = seed_noise64
