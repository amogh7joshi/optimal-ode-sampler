"""Comparison-space featurizers for the EDM2 design: every space maps final latents to an L2-normalised vector (grad path checkpoints each chunk)."""
import os
import pickle
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import edm2_common  # noqa: F401 (puts dnnlib / torch_utils on sys.path for the detector pickle)
import oc_edm2 as oc

SPACES = ('dinob', 'latent', 'pixel', 'incep', 'dinos', 'dinol', 'rand', 'dinoml')
ML_BLOCKS = (3, 7, 11)
INCEPTION = Path(oc.X).parent / 'edm_cifar' / 'ckpt' / 'inception-2015-12-05.pkl'
PIXEL_SIZE = 64


def load_vit(name, pretrained, device):
    torch.hub.set_dir(os.path.expanduser('~/.cache/torch/hub'))
    if not pretrained:
        torch.manual_seed(0)
    vit = torch.hub.load(oc.DINO_HUB, name, source='local', pretrained=pretrained).to(device).eval()
    for p in vit.parameters():
        p.requires_grad_(False)
    return vit


def param_checksum(model):
    return float(sum(p.double().sum() for p in model.parameters()))


def load_incep(device):
    with open(INCEPTION, 'rb') as f:
        det = pickle.load(f).eval().to(device)
    for p in det.parameters():
        p.requires_grad_(False)
    return det


def load_model(space, device):
    if space == 'incep':
        return load_incep(device)
    if space in ('dinos', 'dinol', 'dinoml'):
        return load_vit({'dinos': 'dinov2_vits14', 'dinol': 'dinov2_vitl14', 'dinoml': 'dinov2_vitb14'}[space], True, device)
    return load_vit('dinov2_vitb14', False, device) if space == 'rand' else None


def decode_img(vae, scale, bias, z):
    return vae.decode((z - bias) / scale)['sample'].clamp(0, 1)


def vit_feats(vit, img):
    img = F.interpolate(img, size=(224, 224), mode='bicubic', antialias=True, align_corners=False)
    img = (img - oc.MEAN.to(img.device)) / oc.STD.to(img.device)
    return vit(img).float()


def multilayer_feats(vit, img):
    """DINOv2-B mean-pooled patch tokens of blocks 4, 8, 12 (each L2-normalised) + last-block CLS (L2-normalised), concatenated; squared norm 4, so the /d kernel scale matches the CLS one."""
    img = F.interpolate(img, size=(224, 224), mode='bicubic', antialias=True, align_corners=False)
    img = (img - oc.MEAN.to(img.device)) / oc.STD.to(img.device)
    outs = vit.get_intermediate_layers(img, n=list(ML_BLOCKS), return_class_token=True, norm=True)
    return torch.cat([F.normalize(p.float().mean(1), dim=-1) for p, _ in outs] + [F.normalize(outs[-1][1].float(), dim=-1)], dim=-1)


def space_feats(space, model, vae, scale, bias, z):
    if space == 'latent':
        f = z.flatten(1).float()
    else:
        img = decode_img(vae, scale, bias, z)
        if space == 'dinoml':
            return multilayer_feats(model, img)
        if space == 'pixel':
            f = F.adaptive_avg_pool2d(img, PIXEL_SIZE).flatten(1).float()
        elif space == 'incep':
            f = model(img * 255, return_features=True).float()
        else:
            f = vit_feats(model, img)
    return F.normalize(f, dim=-1)


class SpaceFeat:
    """Feature extractor for one comparison space plus its cached bank (refs_dir/bank_<space>.pt)."""

    def __init__(self, ctx, space, refs_dir=str(oc.REFS), device='cuda'):
        assert space in SPACES and space != 'dinob', space
        feat = ctx['feat']
        self.space, self.vae, self.scale, self.bias = space, feat.vae, feat.scale, feat.bias
        self.model = load_model(space, device)
        self.checksum = param_checksum(self.model) if space == 'rand' else None
        path = Path(refs_dir) / f'bank_{space}.pt'
        if not path.exists():
            torch.save(dict(feats=self(torch.load(f'{refs_dir}/bank.pt')['ref'].to(device)).cpu(), checksum=self.checksum), path)
        d = torch.load(path)
        if space == 'rand':
            assert d['checksum'] == self.checksum, 'rand featurizer checksum mismatch'
        self.bank = d['feats'].to(device)

    def call_chunk(self, z):
        return space_feats(self.space, self.model, self.vae, self.scale, self.bias, z)

    def __call__(self, z, grad=False, chunk=2):
        if grad:
            return torch.cat([checkpoint(self.call_chunk, z[i:i + chunk], use_reentrant=False) for i in range(0, len(z), chunk)])
        with torch.no_grad():
            return torch.cat([self.call_chunk(z[i:i + 16]) for i in range(0, len(z), 16)])
