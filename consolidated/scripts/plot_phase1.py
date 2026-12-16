"""Phase I headline figure: FID-50k vs NFE for each model (one panel per model, never pooled): ours MMD-only (3-seed mean +- sd where available), ours MSE-only, strongest classical and learned competitors."""
import json
import re
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = '.'
NFE = (3, 4, 5, 6, 8, 10)


def jsonl(path, key=('method', 'nfe')):
    out = {}
    for l in open(path):
        r = json.loads(l)
        out[(r.get('method'), r.get('nfe'))] = r.get('fid')
    return out


sit = json.load(open(f'{R}/sit_xl2/adm_eval/scores_adm_all.json'))
fd = json.load(open(f'{R}/flowdcn/scores_adm.json'))
edm = jsonl(f'{R}/edm_cifar/results.jsonl')
e2 = jsonl(f'{R}/edm2_img512/results.jsonl')
T = '_cfg1.375ch4'


def s(d, k):
    v = d.get(k)
    return v['fid'] if isinstance(v, dict) else v


PANELS = {
    'SiT-XL/2 ImageNet-256\nCFG 1.375 (4 ch), ADM FID-50k': {
        'Ours MMD-only': ([[s(sit, f'ctl_g1375c4_s_mmd{t}N{n}{T}') for t in ('_', '_sd2_', '_sd3_')] for n in NFE]),
        'Ours MSE-only': [s(sit, f'ctl_g1375c4_s_mse_N{n}{T}') for n in NFE],
        'DSS (released coefficients)': [s(sit, f'dss{n}{T}') for n in NFE],
        'AB3 (best classical, low NFE)': [s(sit, f'ab3_N{n}{T}') for n in NFE],
        'UniPC-3': [s(sit, f'unipc3_N{n}{T}') for n in NFE]},
    'FlowDCN-XL ImageNet-256\nCFG 1.375 (4 ch), ADM FID-50k': {
        'Ours MMD-only': [s(fd, f'ctl_fdcn_mmd_N{n}{T}') for n in NFE],
        'Ours MSE-only': [s(fd, f'ctl_fdcn_mse_N{n}{T}') for n in NFE],
        'DSS (reduced-budget local search)': [s(fd, f'ctl_dss_fdcn_N{n}{T}') for n in NFE],
        'AB3 (best classical, low NFE)': [s(fd, f'ab3_N{n}{T}') for n in NFE],
        'UniPC-3': [s(fd, f'unipc3_N{n}{T}') for n in NFE],
        'BezierFlow (official recipe)': [s(fd, f'ctl_bez_fdcn_N{n}{T}') for n in NFE]},
    'EDM2-S ImageNet-512\nguided (FID preset), FID-50k': {
        'Ours MMD-only': [[e2.get((f'ours_mmd{t}N{n}', n)) for t in ('_', '_sd2_', '_sd3_')] for n in NFE],
        'Ours MSE-only': [e2.get((f'ours_mse_N{n}', n)) for n in NFE],
        'GITS (searched schedule, iPNDM)': [e2.get(('gits_ipndm', n)) for n in NFE],
        'iPNDM (EDM schedule)': [e2.get(('ipndm_poly7', n)) for n in NFE],
        'DPM-Solver++(3M) (EDM schedule)': [e2.get(('dpmpp3m_poly7', n)) for n in NFE]},
    'EDM CIFAR-10 (unconditional)\nEDM fid.py FID-50k': {
        'Ours MMD-only': [[edm.get((f'ctl_s_mmd{t}N{n}', n)) for t in ('_', '_r2_', '_r3_')] for n in NFE],
        'Ours MSE-only': [edm.get((f'ctl_s_mse_N{n}', n)) for n in NFE],
        'GAS (released students)': [edm.get(('GAS', n)) for n in NFE],
        'BezierFlow (official recipe)': [edm.get(('BezierFlow', n)) for n in NFE],
        'AMED-Plugin (released, AFS)': [edm.get(('AMED-Plugin-iPNDM', n)) for n in NFE],
        'iPNDM': [edm.get(('ipndm', n)) for n in NFE]},
}
COL = {'Ours MMD-only': '#257de0', 'Ours MSE-only': '#257de0'}
OTHER = ['#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
fig, axes = plt.subplots(1, 4, figsize=(21, 5.4), dpi=140)
for ax, (title, series) in zip(axes, PANELS.items()):
    k = 0
    for label, vals in series.items():
        xs, ys, es = [], [], []
        for n, v in zip(NFE, vals):
            if isinstance(v, list):
                v = [x for x in v if x]
                if not v:
                    continue
                xs.append(n); ys.append(st.mean(v)); es.append(st.stdev(v) if len(v) > 1 else 0)
            elif v:
                xs.append(n); ys.append(v); es.append(0)
        if not xs:
            continue
        c = COL.get(label) or OTHER[k % len(OTHER)]
        if label not in COL:
            k += 1
        ax.errorbar(xs, ys, yerr=es if any(es) else None, color=c, ls='--' if 'MSE' in label else '-', lw=2, marker='o' if 'Ours' in label else 's', ms=5,
                    capsize=3, label=label + (' (3-seed mean +- sd)' if any(es) else ''))
    ax.set_yscale('log'); ax.set_xticks(NFE); ax.set_title(title, fontsize=9.5)
    ax.set_xlabel('NFE (network evaluations per image)'); ax.grid(True, which='both', color='#e6e6e6', lw=0.6)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc='upper right')
axes[0].set_ylabel('FID-50k (lower is better, log scale)')
fig.suptitle('Phase I: few-step samplers, all run locally on the same checkpoint and evaluator per model (models never pooled)', fontsize=11)
fig.tight_layout()
fig.savefig(f'{R}/consolidated/phase1_fid_vs_nfe.png')
print('saved')
