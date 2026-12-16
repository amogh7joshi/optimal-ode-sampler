"""SOTA few-step solvers (diffusers DPM-Solver++ / UniPC with flow sigmas) driven by the SiT guided velocity."""
import os
import sys

sys.path.insert(0, 'sit_xl2/scripts')

import torch
from diffusers import DPMSolverMultistepScheduler, UniPCMultistepScheduler

from sit_common import DEV, ROOT, velocity

OUT = f'{ROOT}/sota'
METHODS = {
    'dpmpp2m': ('dpm', 2, 1.0),
    'dpmpp3m': ('dpm', 3, 1.0),
    'unipc2': ('unipc', 2, 1.0),
    'unipc3': ('unipc', 3, 1.0),
    'dpmpp2m_shift3': ('dpm', 2, 3.0),
}


def make_scheduler(method, n):
    kind, order, shift = METHODS[method]
    kw = dict(use_flow_sigmas=True, flow_shift=shift, prediction_type='flow_prediction', solver_order=order, final_sigmas_type='zero',
              lower_order_final=True)
    sched = DPMSolverMultistepScheduler(algorithm_type='dpmsolver++', **kw) if kind == 'dpm' else UniPCMultistepScheduler(**kw)
    sched.set_timesteps(n, device=DEV)
    return sched


@torch.no_grad()
def solve(net, x, y, method, n):
    """sigma = 1 - t; diffusers flow prediction is v_d = noise - data = -u(x, t = 1 - sigma)."""
    sched = make_scheduler(method, n)
    for i, ts in enumerate(sched.timesteps):
        sigma = float(sched.sigmas[i])
        v_d = -velocity(net, x, 1.0 - sigma, y)
        x = sched.step(v_d, ts, x).prev_sample
    return x


@torch.no_grad()
def sample_sota(net, noise, y, method, n, batch):
    return torch.cat([solve(net, noise[i:i + batch].to(DEV), y[i:i + batch].to(DEV), method, n).cpu() for i in range(0, len(noise), batch)])
