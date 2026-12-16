"""Sanity for the FlowDCN port: C=0 / xi=0 control paths (gen_arm_fdcn ctl-with-xi, design rollout) reproduce the euler_N5 arm on 125 images."""
import os
import sys

os.environ['SIT_GUIDANCE'] = 'g1375c4'
sys.path.insert(0, 'flowdcn/scripts')

import numpy as np
import torch

import design_fdcn as dz
import flowdcn_common as fc
import gen_arm_fdcn as gf
from sit_common import make_pairs

N = 5
noise, y = make_pairs(20, 50000, balanced=True)
x, yy = noise[:125].to(fc.DEV), y[:125].to(fc.DEV)
net = fc.load_model()
dt, C = gf.ga.arm_spec(f'euler_N{N}')
ref = gf.ga.multistep(net, x, yy, dt, C, 1.375, True)
a = gf.multistep_xi(net, x, yy, dt, C, np.zeros(N), 1.375)
w = torch.full((N,), float(np.log(1.0 / N)), device=fc.DEV)
b = dz.sample(net, x, yy, w, torch.zeros(N, N, device=fc.DEV), torch.zeros(N, device=fc.DEV), 125).to(fc.DEV)
scale = float(ref.abs().max())
print('sanity euler_N5 max|diff| ctl_xi0', float((a - ref).abs().max()), 'design_rollout', float((b - ref).abs().max()), 'scale', scale, flush=True)
