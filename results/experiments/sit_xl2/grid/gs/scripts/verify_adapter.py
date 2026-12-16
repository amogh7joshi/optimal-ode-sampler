"""Gate checks of the fixed gs_flow adapter on 16 calib noises: GS-init == DPM3M (N4), DPM3M-32 vs the dopri5 teacher."""
import json
import sys
sys.path.insert(0, '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/sit_xl2/grid/gs/scripts')
import torch
import gs_flow as g

model = sys.argv[1]
den = g.FlowDenoiser(model)
noise, y, ref = g.load_refs(g.MODELS[model]['calib'], 'calib')
n, y, r = noise[:16], y[:16], ref[:16]
out = dict(model=model, sigma_max=g.SIGMA_MAX)
with torch.no_grad():
    for nfe in (4, 6):
        gs = g.build(den, nfe)
        sig = gs.model.sigma(gs.solver.get_time_steps().detach())
        z = g.sample(gs, n, y)
        out[f'N{nfe}_rel_gsinit_vs_dpm3m'] = g.rel(z, g.dpm3m(den, gs, n, y, sig))
        out[f'N{nfe}_sigmas'] = [round(v, 4) for v in sig.tolist()]
    gs32 = g.build(den, 32)
    sig32 = gs32.model.sigma(gs32.solver.get_time_steps().detach())
    out['rel_dpm3m32_lof_vs_teacher'] = g.rel(g.dpm3m(den, gs32, n, y, sig32, lower_order_final=True), r)
    poly = g.solvers.get_schedule(33, 0.002, g.SIGMA_MAX, device='cuda', schedule_type='polynomial', schedule_rho=7)
    out['rel_dpm3m32_poly_lof_vs_teacher'] = g.rel(g.solvers.dpm_pp_sampler(den, n, class_labels=y, num_steps=33, sigma_min=0.002, sigma_max=g.SIGMA_MAX, afs=False,
                                                                            t_steps=poly, max_order=3, predict_x0=True, lower_order_final=True), r)
    out['rel_dpm3m32_nolof_vs_teacher'] = g.rel(g.dpm3m(den, gs32, n, y, sig32), r)
print('RESULT', json.dumps(out), flush=True)
