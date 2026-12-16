"""FlowDCN-XL-2M ImageNet-256 (MCG-NJU/FlowDCN): LinearScheduler flow, t=0 noise -> t=1 data, i.e. already the SiT time convention (no remapping).
Official CFG (src/diffusion/base/guidance.simple_guidance_fn): v = v_uncond + w (v_cond - v_uncond) on ALL 4 latent channels, null class 1000, no guidance interval, w=1.375 for the 2.01 FID row."""
import os
import sys

F = 'flowdcn'
sys.path.insert(0, os.path.join(F, 'vendor', 'FlowDCN'))

import torch

from src.models.flowdcn import FlowDCN

DEV = 'cuda'
NULL = 1000
CFG = 1.375
CKPT = os.path.join(F, 'ckpt', 'FlowDCN-XL-2M-R256.pth')


def load_model():
    net = FlowDCN(input_size=32, patch_size=2, in_channels=4, num_groups=16, hidden_size=1152, num_blocks=28, num_classes=1000, learn_sigma=True)
    ckpt = torch.load(CKPT, map_location='cpu', mmap=True, weights_only=False)
    ema = ckpt['optimizer_states'][0]['ema']  # official loader (model_loader.py): EMA tensors copied into denoiser.parameters() in order
    params = list(net.parameters())
    assert len(ema) == len(params)
    for w, p in zip(ema, params):
        assert w.shape == p.shape
        p.data.copy_(w)
    del ckpt
    net = net.to(DEV).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def guided_velocity(net, x, t, y, cfg=CFG):
    """Official simple CFG on all channels; t scalar."""
    b = x.shape[0]
    t = torch.full((2 * b,), float(t), device=x.device)
    cond, uncond = net(torch.cat([x, x]), t, torch.cat([y, torch.full_like(y, NULL)])).chunk(2)
    return uncond + cfg * (cond - uncond)


def velocity(net, x, t, y, cfg=CFG):
    """Same guided velocity with t a (possibly grad-carrying) scalar tensor, for dopri5 refs and the differentiable design."""
    b = x.shape[0]
    t = torch.as_tensor(t, dtype=torch.float32, device=x.device).expand(2 * b)
    cond, uncond = net(torch.cat([x, x]), t, torch.cat([y, torch.full_like(y, NULL)])).chunk(2)
    return uncond + cfg * (cond - uncond)


@torch.no_grad()
def affine_rollout(net, z, y, p, cfg=CFG):
    """BezierFlow Euler student in its rescaled space: z <- a z + b v(z / c_in, tau); output is z_N (the official sampler decodes it directly)."""
    for a, b, c, tau in zip(p['a'], p['b'], p['c_in'], p['tau']):
        z = a * z + b * guided_velocity(net, z / c, tau, y, cfg)
    return z
