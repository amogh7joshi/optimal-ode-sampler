"""C=0 DDIM control of our rollout vs the baseline euler_poly7 hook on seeds 0-63: max abs latent diff per NFE."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm2_common as ec  # noqa: E402
import oc_edm2 as oc  # noqa: E402
import solvers_edm2 as sb  # noqa: E402

net, gnet, enc, w = ec.load_nets(oc.PRESET)
seeds = list(range(64))
out = {}
with torch.no_grad():
    for n in (3, 4, 5, 6):
        w0, C0, _ = oc.init_params('ddim', n)
        sig = oc.sigmas_from_w(torch.tensor(w0, dtype=torch.float32, device='cuda'))
        ctl = (sig, torch.zeros(n, n, device='cuda'), None)
        z0 = torch.cat([ec.sample(oc.ctl_hook, net, gnet, seeds[i:i + 32], w, control=ctl)[0] for i in (0, 32)])
        zb = torch.cat([ec.sample(sb.make_hook('euler_poly7', n), net, gnet, seeds[i:i + 32], w)[0] for i in (0, 32)])
        out[n] = dict(max_abs=float((z0 - zb.float()).abs().max()), rel_l2=float((z0 - zb.float()).norm() / zb.float().norm()), absmax=float(zb.abs().max()))
print(json.dumps(out), flush=True)
