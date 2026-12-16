"""Sanity for the EDM2 OC port: DDIM control == Euler (ours and the baseline agent's hook if present), timing per guided call / decode, design iteration memory + time, 2-min MMD design."""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_edm2 as de  # noqa: E402
import edm2_common as ec  # noqa: E402
import oc_edm2 as oc  # noqa: E402

R = oc.X / 'refs_sanity'
out = {}
ctx = oc.load_ctx()
net, gnet, w = ctx['net'], ctx['gnet'], ctx['w']
seeds = list(range(2000000, 2000032))
noise, labels = oc.seed_inputs(net, seeds)
with torch.no_grad():
    w0, C0, _ = oc.init_params('ddim', 4)
    sig = oc.sigmas_from_w(torch.tensor(w0, dtype=torch.float32, device='cuda'))
    out['ddim_grid_max_rel_err'] = float(((sig.double().cpu() - torch.tensor(oc.rho_sigmas(4))) / torch.tensor(oc.rho_sigmas(4))).abs().max())
    z_ctl = oc.rollout(net, gnet, w, noise, labels, sig, torch.zeros(4, 4, device='cuda'))
    z_eul = oc.euler_reference(net, gnet, w, noise, labels, 4)
    out['ddim_ctl_vs_own_euler_maxabs'] = float((z_ctl - z_eul).abs().max())
    out['latent_absmax'] = float(z_eul.abs().max())
    lat_hook, _ = ec.sample(oc.ctl_hook, net, gnet, seeds, w, control=(sig, torch.zeros(4, 4, device='cuda'), None))
    out['ctl_hook_vs_rollout_maxabs'] = float((lat_hook - z_ctl).abs().max())
    try:
        import solvers_edm2 as sb
        names = [k for k in dir(sb) if 'euler' in k.lower() and callable(getattr(sb, k))]
        out['baseline_euler_candidates'] = names
        for k in names:
            for kw in ({'nfe': 4}, {'num_steps': 4}, {'steps': 4}):
                try:
                    zb, _ = ec.sample(getattr(sb, k), net, gnet, seeds, w, **kw)
                    out[f'baseline_{k}_{list(kw)[0]}_vs_ctl_maxabs'] = float((zb.float() - z_ctl).abs().max())
                    break
                except Exception as e:
                    out[f'baseline_{k}_{list(kw)[0]}_err'] = repr(e)[:200]
    except Exception as e:
        out['baseline_import_err'] = repr(e)[:200]
    seeds64 = list(range(64))
    torch.cuda.synchronize()
    t0 = time.time()
    lat, _ = ec.sample(oc.ctl_hook, net, gnet, seeds64, w, control=(oc.sigmas_from_w(torch.tensor(oc.init_params('ddim', 10)[0], dtype=torch.float32, device='cuda')), torch.zeros(10, 10, device='cuda'), None))
    torch.cuda.synchronize()
    out['guided_call_s_per_1k_imgs'] = (time.time() - t0) / 64 / 10 * 1000
    t0 = time.time()
    ec.decode(ctx['encoder'], lat)
    torch.cuda.synchronize()
    out['decode_s_per_1k'] = (time.time() - t0) / 64 * 1000
print(json.dumps(out), flush=True)
oc.make_refs(ctx, 'val', R, n=64, steps=32)
oc.make_refs(ctx, 'bank', R, n=256, steps=32)
common = dict(refs_dir=str(R), calib_split='val', test_split='val', out_dir=str(R / 'controls'))
for a in [de.Args(name='t_mse_N10', n=10, objective='mse', max_iters=5, val_every_s=1e9, **common),
          de.Args(name='t_mmdxi_N10', n=10, objective='mmd', xi=True, max_iters=3, val_every_s=1e9, **common),
          de.Args(name='s_mmd_N4', n=4, objective='mmd', budget_s=120, val_every_s=30, **common)]:
    r = de.main(a, ctx)
    out[a.name] = {k: r[k] for k in ('iters', 's_per_iter', 'peak_mem_gb', 'val_init', 'val_best', 'best_it', 'test_mse', 'test_mmd', 'gpu_min')}
json.dump(out, open(oc.X / 'logs' / 'ours_sanity.json', 'w'), indent=1)
print(json.dumps(out), flush=True)
