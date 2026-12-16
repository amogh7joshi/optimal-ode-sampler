"""Shared pieces of the distribution-level design: differentiable decode + DINOv2 CLS features, unbiased cubic-kernel MMD2, feature bank."""
import os
import sys

sys.path.insert(0, 'sit_xl2/scripts')

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from sit_common import DEV, GUIDANCE, ROOT, guided_path

OUT = f'{ROOT}/distribution'
DINOV2_HUB_DIR = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
N_BANK = 2000


def load_dino():
    net = torch.hub.load(DINOV2_HUB_DIR, 'dinov2_vitb14', source='local', pretrained=True).to(DEV).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def dino_feats(dino, img01):
    """L2-normalised CLS features of images in [0, 1]; 224 bicubic antialiased, ImageNet mean/std; differentiable."""
    x = F.interpolate(img01, size=(224, 224), mode='bicubic', antialias=True, align_corners=False)
    x = (x - MEAN.to(x.device)) / STD.to(x.device)
    return F.normalize(dino(x).float(), dim=-1)


def latent_feats(vae, dino, z):
    img = (vae.decode(z / 0.18215).sample + 1) / 2
    return dino_feats(dino, img.clamp(0, 1))


def feats_grad(vae, dino, z):
    return checkpoint(latent_feats, vae, dino, z, use_reentrant=False)


@torch.no_grad()
def feats_nograd(vae, dino, z, chunk=32):
    return torch.cat([latent_feats(vae, dino, z[i:i + chunk]) for i in range(0, len(z), chunk)])


@torch.no_grad()
def bank_feats(dino):
    if GUIDANCE != 'g15c3':
        return torch.load(guided_path(f'{OUT}/bank.pt')).to(DEV)
    imgs = np.load(f'{ROOT}/fid/ref_shard0.npy', mmap_mode='r')[:N_BANK]
    out = [dino_feats(dino, torch.from_numpy(np.ascontiguousarray(imgs[i:i + 100])).to(DEV).float() / 255) for i in range(0, N_BANK, 100)]
    return torch.cat(out)


def mmd2(a, b):
    """Unbiased squared MMD with the KID kernel (a.b / d + 1)^3."""
    d = a.shape[1]
    kaa = (a @ a.T / d + 1) ** 3
    kbb = (b @ b.T / d + 1) ** 3
    kab = (a @ b.T / d + 1) ** 3
    n, m = len(a), len(b)
    return (kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean()
