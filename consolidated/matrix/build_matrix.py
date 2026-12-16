"""Builds the benchmark results matrix (filled and unfilled cells) from every result file -> matrix.json for the 'OC sampler: benchmark results matrix' artifact."""
import json
import os
import statistics as st
from datetime import datetime, timezone

R = '.'
NFE = [3, 4, 5, 6, 8, 10]
T = '_cfg1.375ch4'


def jl(path):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            out[(r.get('method'), r.get('nfe'), r.get('dataset'))] = r
    return out


sit = json.load(open(f'{R}/sit_xl2/adm_eval/scores_adm_all.json'))
fd = json.load(open(f'{R}/flowdcn/scores_adm.json'))
e2 = jl(f'{R}/edm2_img512/results.jsonl')
ec = jl(f'{R}/edm_cifar/results.jsonl')
ff = {}
if os.path.exists(f'{R}/edm_ffhq_afhq/results.jsonl'):
    for l in open(f'{R}/edm_ffhq_afhq/results.jsonl'):
        r = json.loads(l)
        ds = r.get('dataset') or str(r.get('notes', '')).split(';')[0].replace('dataset', '').strip().lower()
        ff[(r.get('method'), r.get('nfe'), ds)] = r
dit_path = f'{R}/dit_xl2/scores_adm.json'
dit = json.load(open(dit_path)) if os.path.exists(dit_path) else {}
rows = []


def add(model, setting, metric, group, method, budget, fn, pending, note=''):
    for n in NFE:
        v = fn(n)
        sd = None
        if isinstance(v, list):
            v = [x for x in v if x is not None]
            sd = round(st.stdev(v), 2) if len(v) > 1 else None
            v = round(st.mean(v), 2) if v else None
        status = 'done' if v is not None else (pending(n) if callable(pending) else pending)
        rows.append(dict(model=model, setting=setting, metric=metric, group=group, method=method, budget=budget, nfe=n,
                         value=None if v is None else round(v, 2), sd=sd, status=status, note=note))


def g(d, k, f='fid'):
    v = d.get(k)
    return v.get(f) if isinstance(v, dict) else None


# SiT-XL/2
M, S, MET = 'SiT-XL/2 ImageNet-256', 'CFG 1.375, all 4 channels', 'ADM FID-50k'
add(M, S, MET, 'ours', 'Ours, MMD only (3-seed mean)', 'ours ~30 GPU-min', lambda n: [g(sit, f'ctl_g1375c4_s_mmd{t}N{n}{T}') for t in ('_', '_sd2_', '_sd3_')], 'not run')
add(M, S, MET, 'ours', 'Ours, MSE only', 'ours ~30 GPU-min', lambda n: g(sit, f'ctl_g1375c4_s_mse_N{n}{T}'), 'not run')
add(M, S, MET, 'learned', 'DSS (released coefficients)', 'released', lambda n: g(sit, f'dss{n}{T}'), lambda n: 'not released' if n < 5 else 'not run')
for k, lab in [('ab3', 'AB3'), ('unipc3', 'UniPC-3'), ('dpmpp2m', 'DPM-Solver++(2M)'), ('ab2', 'AB2'), ('heun', 'Heun'), ('euler', 'Euler')]:
    add(M, S, MET, 'classical', lab, '-', lambda n, k=k: g(sit, f'{k}_N{n}{T}'), lambda n, k=k: 'n/a (odd NFE)' if k == 'heun' and n % 2 else 'not run')
add(M, S, MET, 'learned', 'BezierFlow', 'official recipe', lambda n: None, 'not run: no SiT port (deadline)')
# FlowDCN
M, S = 'FlowDCN-XL ImageNet-256', 'CFG 1.375, all 4 channels'
add(M, S, MET, 'ours', 'Ours, MMD only', 'ours ~24 GPU-min', lambda n: g(fd, f'ctl_fdcn_mmd_N{n}{T}'), 'not run')
add(M, S, MET, 'ours', 'Ours, MMD + time shift', 'ours ~24 GPU-min', lambda n: g(fd, f'ctl_fdcn_mmdxi_N{n}{T}'), 'not run')
add(M, S, MET, 'ours', 'Ours, MSE only', 'ours ~24 GPU-min', lambda n: g(fd, f'ctl_fdcn_mse_N{n}{T}'), 'not run')
add(M, S, MET, 'learned', 'DSS, full budget (12.5k iters)', 'official recipe', lambda n: g(fd, f'ctl_dss_full_fdcn_N{n}{T}'), 'not run', 'FAILED training reproduction (paper N10 2.35); teacher Euler-100 substitute; N8 > N6, N10 diverged (337)')
add(M, S, MET, 'learned', 'DSS, reduced budget (~200 iters)', 'reduced', lambda n: g(fd, f'ctl_dss_fdcn_N{n}{T}'), 'not run', 'superseded by full budget')
add(M, S, MET, 'learned', 'BezierFlow (official recipe)', 'official recipe', lambda n: g(fd, f'ctl_bez_fdcn_N{n}{T}'), 'not run')
for k, lab in [('ab3', 'AB3'), ('unipc3', 'UniPC-3'), ('ab2', 'AB2'), ('dpmpp2m', 'DPM-Solver++(2M)'), ('heun', 'Heun'), ('euler', 'Euler')]:
    add(M, S, MET, 'classical', lab, '-', lambda n, k=k: g(fd, f'{k}_N{n}{T}'), lambda n, k=k: 'n/a (odd NFE)' if k == 'heun' and n % 2 else 'not run')
# EDM2
M, S = 'EDM2-S ImageNet-512', 'guidance preset tuned for FID'
for metric, f in (('FID-50k', 'fid'), ('FD-DINOv2-50k', 'fd_dinov2')):
    E = lambda m, n, f=f: (e2.get((m, n, None)) or {}).get(f)
    add(M, S, metric, 'ours', 'Ours, MMD only (3-seed mean)', 'ours ~26 GPU-min', lambda n: [E(f'ours_mmd{t}N{n}', n) for t in ('_', '_sd2_', '_sd3_')], 'not run')
    add(M, S, metric, 'ours', 'Ours, MMD + time shift', 'ours ~26 GPU-min', lambda n: E(f'ours_mmdxi_N{n}', n), 'not run')
    add(M, S, metric, 'ours', 'Ours, MSE only', 'ours ~26 GPU-min', lambda n: E(f'ours_mse_N{n}', n), 'not run')
    add(M, S, metric, 'learned', 'GS, full recipe (30k iters)', 'official recipe', lambda n: E(f'gs_A_N{n}', n), lambda n: 'running' if n <= 6 else 'not run: full recipe 20+ GPU-h per N (deadline)')
    add(M, S, metric, 'learned', 'GAS, full recipe (30k iters)', 'official recipe', lambda n: E(f'gas_A_N{n}', n), lambda n: 'running (~1 day)' if n <= 6 else 'not run')
    add(M, S, metric, 'learned', 'GS, equal budget', 'equal (25 GPU-min)', lambda n: E(f'gs_B_N{n}', n), 'not run', 'N6 under-trained at this budget')
    add(M, S, metric, 'learned', 'GAS, equal budget', 'equal (25 GPU-min)', lambda n: E(f'gas_B_N{n}', n), 'not run', 'N6 collapsed at this budget')
    add(M, S, metric, 'learned', 'GS solver form + our MMD', 'equal (25 GPU-min)', lambda n: E(f'gsmmd_B_N{n}', n), 'not run')
    add(M, S, metric, 'learned', 'DSS, full recipe', 'official recipe (batch 16)', lambda n: E(f'dss_A_N{n}', n), lambda n: 'queued' if n <= 6 else 'not run', 'INVALID port: raw timedeltas sum 0.78-0.87, sampling stops early; dssfix rerun')
    add(M, S, metric, 'learned', 'DSS, equal budget', 'equal (25 GPU-min)', lambda n: E(f'dss_B_N{n}', n), 'not run', 'INVALID port: raw timedeltas, sampling stops early; dssfix rerun')
    add(M, S, metric, 'learned', 'LD3, full recipe', 'official recipe (latent L2)', lambda n: E(f'ld3_A_N{n}', n), 'not run')
    add(M, S, metric, 'learned', 'LD3, equal budget', 'equal (25 GPU-min)', lambda n: E(f'ld3_B_N{n}', n), 'not run')
    add(M, S, metric, 'learned', 'AMED-Solver, full recipe (fixed)', 'recipe + 32-step teacher', lambda n: E(f'amed2_A_N{n}', n), 'not run', 'N5-6 suspect (worse than N4)')
    add(M, S, metric, 'learned', 'AMED-Solver, equal budget (fixed)', 'equal (25 GPU-min)', lambda n: E(f'amed2_B_N{n}', n), 'not run', 'N5-6 suspect')
    for k, lab in [('gits_ipndm', 'GITS (searched schedule, iPNDM)'), ('ipndm_poly7', 'iPNDM'), ('dpmpp3m_poly7', 'DPM-Solver++(3M)'), ('unipc3_poly7', 'UniPC-3'), ('euler_poly7', 'Euler')]:
        add(M, S, metric, 'classical', lab, '-', lambda n, k=k: E(k, n), 'not run')
# EDM CIFAR-10
M, S, MET = 'EDM CIFAR-10', 'unconditional', 'FID-50k'
C = lambda m, n: (ec.get((m, n, None)) or {}).get('fid')
add(M, S, MET, 'ours', 'Ours, MMD only (3-seed mean)', 'ours ~25 GPU-min', lambda n: [C(f'ctl_s_mmd{t}N{n}', n) for t in ('_', '_r2_', '_r3_')], 'not run')
add(M, S, MET, 'ours', 'Ours, MSE only', 'ours ~25 GPU-min', lambda n: C(f'ctl_s_mse_N{n}', n), 'not run')
for k, lab, grp in [('GAS', 'GAS (released)', 'learned'), ('GS', 'GS (released)', 'learned'), ('BezierFlow', 'BezierFlow', 'learned'), ('LD3', 'LD3', 'learned'),
                    ('GITS', 'GITS', 'learned'), ('AMED-Plugin-iPNDM', 'AMED-Plugin (released, AFS)', 'learned'), ('AMED-Solver', 'AMED-Solver (released, AFS)', 'learned'),
                    ('DPM-Solver-v3', 'DPM-Solver-v3 (released EMS)', 'learned'), ('ipndm_afs', 'iPNDM + AFS', 'classical'), ('ipndm', 'iPNDM', 'classical'),
                    ('dpmpp3m', 'DPM-Solver++(3M)', 'classical'), ('unipc3', 'UniPC-3', 'classical'), ('euler', 'Euler', 'classical')]:
    add(M, S, MET, grp, lab, '-', lambda n, k=k: C(k, n), 'not released / not run')
# EDM FFHQ / AFHQv2
for ds, M in (('ffhq', 'EDM FFHQ-64'), ('afhq', 'EDM AFHQv2-64')):
    def F(m, n, ds=ds):
        r = ff.get((m, n, ds)) or ff.get((m, n, {'ffhq': 'ffhq-64x64', 'afhq': 'afhqv2-64x64'}[ds])) or ff.get((m, n, {'ffhq': 'ffhq64', 'afhq': 'afhqv2'}[ds]))
        return r.get('fid') if r else None
    add(M, 'unconditional', 'FID-50k', 'ours', 'Ours, MMD only', 'ours ~25 GPU-min', lambda n, F=F: F(f'ctl_ddim_mmd_N{n}', n), 'queued', 'ours3, DDIM init, 1 seed')
    add(M, 'unconditional', 'FID-50k', 'ours', 'Ours, MSE only', 'ours ~25 GPU-min', lambda n, F=F: F(f'ctl_ddim_mse_N{n}', n), 'queued', 'ours3, DDIM init, 1 seed')
    add(M, 'unconditional', 'FID-50k', 'learned', 'GAS (released)', 'released', lambda n, F=F: F('GAS', n), lambda n: 'not released' if n in (3, 5) else 'queued')
    add(M, 'unconditional', 'FID-50k', 'learned', 'GS (released)', 'released', lambda n, F=F: F('GS', n), lambda n: 'not released' if n in (3, 5) else 'queued')
    if ds == 'ffhq':
        add(M, 'unconditional', 'FID-50k', 'learned', 'AMED-Plugin (released, AFS)', 'released', lambda n, F=F: F('AMED-Plugin-iPNDM', n), 'not released (NFE 3,5,7,9 only)')
        add(M, 'unconditional', 'FID-50k', 'learned', 'AMED-Solver (released, AFS)', 'released', lambda n, F=F: F('AMED-Solver', n), 'not released (NFE 3,5,7,9 only)')
    for k, lab in [('ipndm_afs', 'iPNDM + AFS'), ('ipndm', 'iPNDM'), ('dpmpp3m', 'DPM-Solver++(3M)'), ('unipc3', 'UniPC-3'), ('euler', 'Euler')]:
        add(M, 'unconditional', 'FID-50k', 'classical', lab, '-', lambda n, k=k, F=F: F(k, n), 'queued')
# DiT-XL/2
M, S, MET = 'DiT-XL/2 ImageNet-256', 'CFG 1.5, 3 channels', 'ADM FID-50k'
add(M, S, MET, 'ours', 'Ours, MMD only (last iterate, 3-seed mean)', 'ours ~30 GPU-min', lambda n: [g(dit, k) for k in dit if k.startswith(f'ctl_dit_mmdlast_N{n}_s') and '_final' in k] or None, lambda n: 'running' if n <= 6 else 'not run: N3-6 only (deadline)')
add(M, S, MET, 'ours', 'Ours, MSE only', 'ours', lambda n: None, 'not run (deadline)')
add(M, S, MET, 'learned', 'DSS', 'official recipe', lambda n: None, 'not run: no DiT port (paper Table 2: N5 7.40, N6 3.94; reference only)')
for k, lab in [('ipndm', 'iPNDM'), ('dpmpp3m', 'DPM-Solver++(3M)'), ('unipc3', 'UniPC-3'), ('dpmpp2m', 'DPM-Solver++(2M)'), ('heun', 'Heun'), ('euler', 'Euler')]:
    add(M, S, MET, 'classical', lab, '-', lambda n, k=k: g(dit, f"{k}_N{n}_cfg1.5{'_nothr' if k in ('dpmpp2m', 'dpmpp3m', 'unipc3') else ''}"), lambda n, k=k: 'n/a (odd NFE)' if k == 'heun' and n % 2 else 'not run')
for M in ('Stable Diffusion 1.5, MS-COCO', 'FLUX or SD3, MS-COCO'):
    add(M, 'text-to-image', 'FID-30k + CLIP score', 'ours', 'Ours, MMD only', 'ours', lambda n: None, 'not run: not built (deadline)')
    add(M, 'text-to-image', 'FID-30k + CLIP score', 'learned', 'Released learned solvers (GAS sd-v1, AYS ...)', 'released', lambda n: None, 'running' if M.startswith('Stable') else 'not run: not started (deadline)')
    add(M, 'text-to-image', 'FID-30k + CLIP score', 'classical', 'Classical solvers', '-', lambda n: None, 'running' if M.startswith('Stable') else 'not run: not started (deadline)')
for r in rows:
    r['id'] = f"{r['model']}|{r['metric']}|{r['method']}|{r['nfe']}"
now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
json.dump(dict(rows=rows, meta=[dict(label='build_matrix.py', value=open(__file__).read(), type='code', lang='python'), dict(label='Built', value=now)]),
          open(f'{R}/consolidated/matrix/matrix.json', 'w'))
print(len(rows), 'rows;', sum(r['status'] == 'done' for r in rows), 'filled', now)
