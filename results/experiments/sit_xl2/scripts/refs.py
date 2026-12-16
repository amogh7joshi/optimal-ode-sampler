"""Fine dopri5 references for the design set (seed 0, 256), the test set (seed 1, 1000) and the 8 panel classes (seed 3)."""
import time

import torch

from sit_common import PANEL_CLASSES, ROOT, load_model, make_pairs, reference

TOL = 1e-5
net = load_model()
out = dict(tol=TOL)
sets = dict(design=make_pairs(0, 256), test=make_pairs(1, 1000), panel=(make_pairs(3, 8)[0], torch.tensor(PANEL_CLASSES)))
for name, (noise, y) in sets.items():
    t0 = time.time()
    ref, nfe = reference(net, noise, y, TOL, 128)
    out[name] = dict(noise=noise, y=y, ref=ref, nfe=nfe, sec=time.time() - t0)
    print(name, 'nfe', nfe, f'{time.time() - t0:.0f}s', flush=True)
torch.save(out, f'{ROOT}/refs.pt')
