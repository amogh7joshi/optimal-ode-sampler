"""Per-sample helpers: per-sample-time velocity and multistep with per-sample (h, c)."""
import sys

sys.path.insert(0, 'sit_xl2/scripts')

import torch
from torch.utils.checkpoint import checkpoint

from sit_common import CFG, NULL, load_model, velocity  # noqa: F401


def velocity_vec(net, x, t_vec, y, cfg=CFG):
    """Guided velocity with a per-sample time vector t_vec [b]."""
    b = x.shape[0]
    xx = torch.cat([x, x])
    yy = torch.cat([y, torch.full_like(y, NULL)])
    return net.forward_with_cfg(xx, torch.cat([t_vec, t_vec]), yy, cfg)[:b]


def step_fn(net, x, y, v_prev, h, c, t):
    v = velocity_vec(net, x, t, y)
    s = (1,) * (x.ndim - 1)
    return x + h.view(-1, *s) * ((1.0 + c.view(-1, *s)) * v - c.view(-1, *s) * v_prev), v


def rollout(net, x, y, h, c, grad):
    """h, c: [b, N]; returns final x. Checkpointed when grad."""
    t = torch.cumsum(h, 1) - h
    v_prev = torch.zeros_like(x)
    for k in range(h.shape[1]):
        if grad:
            x, v_prev = checkpoint(step_fn, net, x, y, v_prev, h[:, k], c[:, k], t[:, k], use_reentrant=False)
        else:
            x, v_prev = step_fn(net, x, y, v_prev, h[:, k], c[:, k], t[:, k])
    return x
