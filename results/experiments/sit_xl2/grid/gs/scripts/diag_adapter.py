"""Adapter diagnosis: pairing sanity (flow Heun vs refs), DPM3M on the GS32 grid vs on an EDM polynomial grid, vs the dopri5 refs."""
import sys
sys.path.insert(0, '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/sit_xl2/grid/gs/scripts')
import torch
import gs_flow as g

model, n = sys.argv[1], int(sys.argv[2])
m = g.MODELS[model]
den = g.FlowDenoiser(model)
noise, y, ref = g.load_refs(m['calib'], 'calib')
noise, y, ref = noise[:n], y[:n], ref[:n]
vel = g.sc.velocity if model == 'sit' else g.fc.velocity


def heun_flow(x, k, t0=0.0, t1=1.0):
    ts = torch.linspace(t0, t1, k + 1, device=x.device)
    for i in range(k):
        a, b = ts[i], ts[i + 1]
        v1 = vel(den.net, x, a, y)
        xp = x + (b - a) * v1
        v2 = vel(den.net, xp, b, y)
        x = x + (b - a) * 0.5 * (v1 + v2)
    return x


with torch.no_grad():
    t0 = 1.0 / (1.0 + 152.16688537597656)
    print('heun256 flow from t0=1/153.17 (start 0.99347*noise) vs ref', g.rel(heun_flow(noise * (1 - t0), 256, t0), ref), flush=True)
    print('heun256 flow to t=1/1.002 vs ref', g.rel(heun_flow(noise.clone(), 256, 0.0, 1 / 1.002), ref), flush=True)
    for smax in (152.0, 2000.0):
        poly = g.solvers.get_schedule(129, 0.002, smax, device='cuda', schedule_type='polynomial', schedule_rho=7)
        o = g.solvers.dpm_pp_sampler(den, noise, class_labels=y, num_steps=129, sigma_min=0.002, sigma_max=smax, afs=False, t_steps=poly, max_order=3,
                                     predict_x0=True, lower_order_final=True)
        print(f'poly{smax} 129pts dpm3 (latents=noise) vs ref', g.rel(o, ref), flush=True)
    x = noise * 152.0
    sg = g.solvers.get_schedule(257, 0.002, 152.0, device='cuda', schedule_type='polynomial', schedule_rho=7)
    for i in range(256):
        a, b = sg[i], sg[i + 1]
        d1 = (x - den(x, a, y)) / a
        xp = x + (b - a) * d1
        d2 = (xp - den(xp, b, y)) / b
        x = x + (b - a) * 0.5 * (d1 + d2)
    print('edm heun 256 poly152 vs ref', g.rel(x, ref), flush=True)
