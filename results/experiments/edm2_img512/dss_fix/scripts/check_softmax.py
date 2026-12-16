"""One-time equivalence check: tiny softmax-dt DSS run, exported control vs search rollout, dt sum and final sigma."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import learned_edm2 as le  # noqa: E402

state = le.LD / 'dssfix_S_state.pt'
srcs, den = le.dss_train([4], 'S', 30, 300, str(state), bs=4, softmax_dt=True, tag='dssfix')
src = srcs[4]
dt, C = le.dss_export(src)
raw = src._raw_timedeltas.detach().cpu().numpy()
print('raw r', raw, 'dt', dt, 'sum dt', dt.sum(), flush=True)
u_final = max(1 - dt.sum(), 0.0)
print(f'final u {u_final:.3e} final sigma {float(le.sigma_of_u(torch.tensor(u_final, dtype=torch.float64))):.5f} sigma_min {le.SMIN}', flush=True)
print(f'export vs search rollout rel L2 (16 samples): {le.dss_verify(den, src):.3e}', flush=True)
print('max |C| lower', float(np.abs(C).max()), flush=True)
