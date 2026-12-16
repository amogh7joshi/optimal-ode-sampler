"""Candidate feature networks phi for the Section L screen; each maps EDM images in [-1, 1] (NCHW) to L2-normalised features."""
import sys

import torch
import torch.nn.functional as F
import torchvision

R = '.'
sys.path.insert(0, f'{R}/edm_cifar/scripts')

import design_edm as de  # noqa: E402

SSL_CKPT = f'{R}/consolidated/regularity_fnet/ckpt/simclr_r18/simclr_resnet18_encoder.pt'
VGG_CKPT = '/home/aj0699/.cache/torch/hub/checkpoints/vgg16-397923af.pth'
VGG_TAPS = (3, 8, 15, 22, 29)
IMAGENET = (torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
CIFAR = (torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1), torch.tensor((0.2470, 0.2435, 0.2616)).view(1, 3, 1, 1))
NAMES = ['ssl_r18_32', 'vgg16_lpips', 'dinov2s_112', 'dinov2b_112']


def to_unit(x):
    return ((x + 1) / 2).clamp(0, 1)


def make_ssl(dev):
    net = torchvision.models.resnet18()
    net.conv1 = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    net.maxpool = torch.nn.Identity()
    net.fc = torch.nn.Identity()
    net.load_state_dict(torch.load(SSL_CKPT, map_location='cpu', weights_only=True))
    net.to(dev).eval().requires_grad_(False)

    def phi(x):
        img = (to_unit(x) - CIFAR[0].to(x.device)) / CIFAR[1].to(x.device)
        return F.normalize(net(img).float(), dim=-1)
    return phi


def make_vgg(dev):
    net = torchvision.models.vgg16()
    net.load_state_dict(torch.load(VGG_CKPT, map_location='cpu', weights_only=True))
    feats = net.features.to(dev).eval().requires_grad_(False)

    def phi(x):
        h = (to_unit(x) - IMAGENET[0].to(x.device)) / IMAGENET[1].to(x.device)
        outs = []
        for i, layer in enumerate(feats[:VGG_TAPS[-1] + 1]):
            h = layer(h)
            if i in VGG_TAPS:
                outs.append(F.normalize(h, dim=1, eps=1e-10).mean((2, 3)))
        return F.normalize(torch.cat(outs, 1).float(), dim=-1)
    return phi


def make_dino(name, size, dev):
    net = torch.hub.load(de.DINOV2_HUB_DIR, name, source='local', pretrained=True).to(dev).eval().requires_grad_(False)

    def phi(x):
        img = F.interpolate(to_unit(x), size=(size, size), mode='bicubic', antialias=True, align_corners=False)
        img = (img - IMAGENET[0].to(x.device)) / IMAGENET[1].to(x.device)
        return F.normalize(net(img).float(), dim=-1)
    return phi


def build(name, dev='cuda'):
    if name == 'ssl_r18_32':
        return make_ssl(dev)
    if name == 'vgg16_lpips':
        return make_vgg(dev)
    return make_dino('dinov2_vits14' if name == 'dinov2s_112' else 'dinov2_vitb14', 112, dev)


@torch.no_grad()
def feats_nograd(phi, x, chunk=100):
    return torch.cat([phi(x[i:i + chunk]) for i in range(0, len(x), chunk)])


if __name__ == '__main__':
    for n in NAMES:
        out = build(n, 'cpu')(torch.rand(2, 3, 32, 32) * 2 - 1)
        print(n, tuple(out.shape), float(out.norm(dim=1).mean()))
