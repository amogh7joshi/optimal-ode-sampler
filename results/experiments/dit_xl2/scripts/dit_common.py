"""DiT-XL/2 ImageNet-256 (official weights, same architecture as the SiT vendor class) as an EDM-form guided denoiser D(x, sigma, y)."""
import os
import sys

S = 'sit_xl2'
sys.path.insert(0, f'{S}/scripts')

import numpy as np
import torch

from sit_common import DEV, NULL, decode, load_vae, make_pairs, SiT_XL_2  # noqa: F401  (sit_common also puts the SiT vendor models on the path)

D = 'dit_xl2'
CKPT = f'{D}/ckpt/DiT-XL-2-256x256.pt'
CFG = 1.5


def vp_tables():
    """DiT diffusion: 1000 linear betas 1e-4..0.02; returns float64 alpha_bar and EDM sigma = sqrt((1-abar)/abar)."""
    betas = np.linspace(1e-4, 0.02, 1000, dtype=np.float64)
    abar = np.cumprod(1.0 - betas)
    return abar, np.sqrt((1.0 - abar) / abar)


ABAR, SIGMA_TAB = vp_tables()
SIGMA_MIN, SIGMA_MAX = float(SIGMA_TAB[0]), float(SIGMA_TAB[-1])


def load_model():
    net = SiT_XL_2(input_size=32, num_classes=1000, learn_sigma=True)
    state = torch.load(CKPT, map_location='cpu')
    net.load_state_dict(state['ema'] if 'ema' in state else state)
    net = net.to(DEV).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


class DiTEDM:
    """Callable D(x, sigma, class_labels) -> x0 estimate for the VP PF-ODE in EDM form (x_edm = x_vp / sqrt(abar)); one call = one NFE (cond + uncond batched).

    Guidance follows DiT's forward_with_cfg: scale cfg on the first 3 eps channels, channel 4 stays conditional; only the eps half of the output is used.
    The discrete timestep fed to the network is the continuous interpolation of sigma onto the 1000-step table.
    """

    def __init__(self, net, cfg=CFG):
        self.net, self.cfg, self.y = net, cfg, None
        self.sigma_min, self.sigma_max = SIGMA_MIN, SIGMA_MAX
        self.log_tab = torch.tensor(np.log(SIGMA_TAB), dtype=torch.float64)
        self.nfe = 0

    def timestep(self, sigma):
        ls = torch.log(torch.as_tensor(sigma, dtype=torch.float64, device='cpu').reshape(-1)[:1]).clamp(self.log_tab[0], self.log_tab[-1])
        i = torch.searchsorted(self.log_tab, ls).clamp(1, 999)
        w = (ls - self.log_tab[i - 1]) / (self.log_tab[i] - self.log_tab[i - 1])
        return float(i - 1 + w)

    def eps(self, x_vp, t, y):
        b = x_vp.shape[0]
        tt = torch.full((2 * b,), t, device=x_vp.device, dtype=torch.float32)
        out = self.net.forward_with_cfg(torch.cat([x_vp, x_vp]), tt, torch.cat([y, torch.full_like(y, NULL)]), self.cfg)[:b]
        return out[:, :4]

    @torch.no_grad()
    def __call__(self, x, sigma, class_labels=None, **kw):
        y = self.y if class_labels is None else class_labels
        s = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).reshape(-1, 1, 1, 1)
        eps = self.eps(x / (1 + s ** 2).sqrt(), self.timestep(sigma), y)
        self.nfe += 1
        return x - s * eps


@torch.no_grad()
def ddim_discrete(net, x, y, steps, cfg=CFG):
    """Official-style respaced DDIM (eta 0): timesteps 0, T/steps, ... on the 1000-step table, eps with DiT guidance; the gate sampler."""
    ts = list(range(0, 1000, 1000 // steps))[::-1]
    abar = torch.tensor(ABAR, dtype=torch.float32, device=x.device)
    dn = DiTEDM(net, cfg)
    for i, t in enumerate(ts):
        a_t = abar[t]
        a_prev = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
        eps = dn.eps(x, float(t), y)
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    return x
