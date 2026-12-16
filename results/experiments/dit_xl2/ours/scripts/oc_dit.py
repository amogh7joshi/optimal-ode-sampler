"""ours3 data-prediction Adams-form rollout (oc_edm2.rollout) on the DiT-XL/2 EDM-form guided denoiser: x_{k+1} = (s_{k+1}/s_k) x_k + (1 - s_{k+1}/s_k) sum_j w_kj D_j.
Differentiable (the timestep conditioning keeps its gradient w.r.t. sigma); values equal DiTEDM.timestep/__call__ in the forward pass. Controls live in ours/controls/<name>.json."""
import json
import math
import sys

sys.path.insert(0, 'dit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/distribution/scripts')

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from dit_common import CFG, D, DEV, NULL, SIGMA_MAX, SIGMA_MIN, SIGMA_TAB

OURS = f'{D}/ours'
CONTROLS = f'{OURS}/controls'
RHO = 7.0
LOG_MAX, LOG_MIN = math.log(SIGMA_MAX), math.log(SIGMA_MIN)
LOG_TAB = torch.tensor(np.log(SIGMA_TAB), dtype=torch.float64)


def timestep(s):
    """Continuous interpolation of sigma onto the 1000-step table, float64, differentiable in s."""
    tab = LOG_TAB.to(s.device)
    ls = torch.log(s.double().reshape(-1)[:1]).clamp(float(tab[0]), float(tab[-1]))
    i = torch.searchsorted(tab, ls.detach()).clamp(1, 999)
    w = (ls - tab[i - 1]) / (tab[i] - tab[i - 1])
    return (i - 1 + w).float()


def guided(net, x, s, y, cfg=CFG):
    """D(x, s, y) = x - s eps, one guided NFE (cond + uncond batched), same arithmetic as DiTEDM.__call__ but with gradients."""
    b = x.shape[0]
    xv = x / (1 + s ** 2).sqrt()
    tt = timestep(s).expand(2 * b)
    eps = net.forward_with_cfg(torch.cat([xv, xv]), tt, torch.cat([y, torch.full_like(y, NULL)]), cfg)[:b][:, :4]
    return x - s * eps


def rho_sigmas(n):
    i = np.arange(n + 1)
    return (SIGMA_MAX ** (1 / RHO) + i / n * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO


def mask(n, device=DEV):
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            if i - j <= 2:
                m[i, j] = 1.0
    return torch.tensor(m, dtype=torch.float32, device=device)


def sigmas_from_w(w):
    frac = torch.cumsum(torch.softmax(w, 0), 0)
    logs = torch.cat([torch.full((1,), LOG_MAX, dtype=w.dtype, device=w.device), LOG_MAX + frac * (LOG_MIN - LOG_MAX)])
    return logs.exp()


def init_params(n):
    """(w0, C0) for the DDIM init: DiT rho-7 grid, C = 0 (= Euler = DDIM)."""
    h = -np.diff(np.log(rho_sigmas(n)))
    return np.log(h / h.sum()), np.zeros((n, n))


def rollout(net, noise, y, sig, C, grad=False):
    """Unit-normal noise -> x at sigma_N = SIGMA_MIN."""
    x = noise * sig[0]
    ds = []
    for i in range(len(sig) - 1):
        ds.append(checkpoint(guided, net, x, sig[i], y, use_reentrant=False) if grad else guided(net, x, sig[i], y))
        wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
        dhat = sum(wts[j] * ds[j] for j in range(i + 1))
        r = sig[i + 1] / sig[i]
        x = r * x + (1.0 - r) * dhat
    return x


def mmd2(a, b):
    """Unbiased squared MMD with the KID kernel (a.b / d + 1)^3."""
    d = a.shape[1]
    kaa, kbb, kab = (a @ a.T / d + 1) ** 3, (b @ b.T / d + 1) ** 3, (a @ b.T / d + 1) ** 3
    n, m = len(a), len(b)
    return (kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean()


def load_control(name, device=DEV):
    p = json.load(open(f'{CONTROLS}/{name}.json'))
    return p, torch.tensor(p['sigmas'], dtype=torch.float32, device=device), torch.tensor(p['C'], dtype=torch.float32, device=device)
