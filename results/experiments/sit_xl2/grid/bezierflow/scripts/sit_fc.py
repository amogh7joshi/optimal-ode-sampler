"""SiT-XL/2 g1375c4 with the flowdcn_common interface bez_train.py expects (same t=0 noise -> t=1 data convention)."""
import os

os.environ.setdefault('SIT_GUIDANCE', 'g1375c4')

import torch

import sit_common as sc

F = 'sit_xl2/grid/bezierflow'
DEV, NULL, CFG, load_model = sc.DEV, sc.NULL, 1.375, sc.load_model


def guided_velocity(net, x, t, y, cfg=CFG):
    b = x.shape[0]
    t = torch.full((2 * b,), float(t), device=x.device)
    cond, uncond = net(torch.cat([x, x]), t, torch.cat([y, torch.full_like(y, NULL)])).chunk(2)
    return uncond + cfg * (cond - uncond)


@torch.no_grad()
def affine_rollout(net, z, y, p, cfg=CFG):
    for a, b, c, tau in zip(p['a'], p['b'], p['c_in'], p['tau']):
        z = a * z + b * guided_velocity(net, z / c, tau, y, cfg)
    return z
