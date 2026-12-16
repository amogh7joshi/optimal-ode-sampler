"""Controlled-comparison calibration data: 1000 calibration noises (seed 30) and 256 validation noises (seed 31), dopri5 tol 1e-5 at CFG 1.5."""
import sys
import time

sys.path.insert(0, 'sit_xl2/scripts')

import torch

from sit_common import ROOT, load_model, make_pairs, reference

net = load_model()
out = dict(tol=1e-5)
for name, (seed, n) in dict(calib=(30, 1000), val=(31, 256)).items():
    t0 = time.time()
    noise, y = make_pairs(seed, n)
    ref, nfe = reference(net, noise, y, 1e-5, 128)
    out[name] = dict(noise=noise, y=y, ref=ref, nfe=nfe)
    print(name, 'nfe', nfe, f'{time.time() - t0:.0f}s', flush=True)
torch.save(out, f'{ROOT}/controlled/refs_calib.pt')
