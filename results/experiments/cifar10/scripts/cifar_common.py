"""Shared pieces: model loading (torchcfm OT-CFM CIFAR-10 EMA UNet), velocity, fp32 samplers, dopri5 reference."""
import os
import sys

ROOT = 'cifar10'
sys.path.insert(0, os.path.join(ROOT, 'vendor'))

import numpy as np
import torch
from torchdiffeq import odeint

from cfm_unet.unet import UNetModelWrapper

CKPT = os.path.join(ROOT, 'ckpt', 'otcfm_cifar10_weights_step_400000.pt')
DEV = 'cuda'


def load_model():
    net = UNetModelWrapper(dim=(3, 32, 32), num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2], num_heads=4,
                           num_head_channels=64, attention_resolutions='16', dropout=0.1).to(DEV)
    state = torch.load(CKPT, map_location=DEV)['ema_model']
    if next(iter(state)).startswith('module.'):
        state = {k[7:]: v for k, v in state.items()}
    net.load_state_dict(state)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def velocity(net, x, t):
    """t scalar (float or 0-d tensor); t=0 noise, t=1 data."""
    t = torch.as_tensor(t, dtype=torch.float32, device=x.device)
    return net(t.expand(x.shape[0]), x)


def make_noise(seed, n):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 32, 32, generator=g)


def multistep(net, x, h, c):
    """x_{k+1} = x_k + h_k [(1+c_k) v_k - c_k v_{k-1}], c_0 = 0; differentiable if h, c are tensors needing grad."""
    t = 0.0
    v_prev = torch.zeros_like(x)
    for k in range(len(h)):
        v = velocity(net, x, t)
        x = x + h[k] * ((1.0 + c[k]) * v - c[k] * v_prev)
        v_prev = v
        t = t + h[k]
    return x


def uniform_controls(n, c_const):
    h = np.full(n, 1.0 / n)
    c = np.full(n, c_const)
    c[0] = 0.0
    return h, c


def to_uint8(x):
    return (x * 127.5 + 128).clip(0, 255).to(torch.uint8)


@torch.no_grad()
def reference(net, x, tol=1e-5):
    """Adaptive dopri5 fine solution, fp32."""
    t_span = torch.tensor([0.0, 1.0], device=x.device)
    return odeint(lambda t, y: velocity(net, y, t), x, t_span, rtol=tol, atol=tol, method='dopri5')[-1]
