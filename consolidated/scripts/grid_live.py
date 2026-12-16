"""Writes consolidated/grid_live.md: one row per (model, method, N) with FID mean +- sd, n_seeds, selection rule, status and notes, from every score file of the oc_sampler study."""
import json
import os
import re
import statistics as st
from datetime import datetime, timezone

R = '.'
T = '_cfg1.375ch4'
NS = (3, 4, 5, 6)


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def load_jl(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                out.append(json.loads(line))
    return out


def adm_vals(d, keys):
    return [d[k]['fid'] for k in keys if isinstance(d.get(k), dict) and d[k].get('fid') is not None]


def jl_vals(rows, methods):
    by = {r.get('method'): r for r in rows if r.get('fid') is not None}
    return [by[m]['fid'] for m in methods if m in by]


def cell(vals):
    if not vals:
        return '', 0
    return (f'{st.mean(vals):.2f} +- {st.stdev(vals):.2f}' if len(vals) > 1 else f'{vals[0]:.2f}'), len(vals)


def keys_like(d, pattern):
    rx = re.compile(pattern)
    return sorted(k for k in d if rx.fullmatch(k))


def main():
    sit = load_json(f'{R}/sit_xl2/adm_eval/scores_adm_all.json')
    fd = load_json(f'{R}/flowdcn/scores_adm.json')
    e2 = load_jl(f'{R}/edm2_img512/results.jsonl')
    ec = load_jl(f'{R}/edm_cifar/results.jsonl')
    gs_sit = load_jl(f'{R}/sit_xl2/grid/gs/results.jsonl')
    gs_fd = load_jl(f'{R}/flowdcn/grid/gs/results.jsonl')
    rows = []

    def add(model, method, n, vals, rule, notes='', expected=True):
        c, k = cell(vals)
        rows.append((model, method, n, c, k, rule, 'done' if k else ('pending' if expected else 'not run'), notes))

    for model, d, tag, pre in (('SiT-XL/2', sit, 'g1375c4_s_', ('', 'sd2_', 'sd3_')), ('FlowDCN-XL', fd, 'fdcn_', ('', 'sd2_', 'sd3_'))):
        for n in NS:
            add(model, 'ours MMD', n, adm_vals(d, [f'ctl_{tag}mmdlast_{p}N{n}_final{T}' for p in pre]), 'last iterate')
            add(model, 'ours MMD', n, adm_vals(d, [f'ctl_{tag}mmdlast_{p}N{n}_ema{T}' for p in pre]), 'EMA 0.95')
            add(model, 'LD3 (sigma_max 80, start t=1/81)', n, adm_vals(d, keys_like(d, rf'grid_ld3_N{n}_s\d+{T}')), 'last iterate', 'official recipe, our refs teacher')
            if n in (4, 6):
                add(model, 'LD3 (sigma_max 1e4)', n, adm_vals(d, keys_like(d, rf'grid_ld3s1e4_N{n}_s\d+{T}')), 'last iterate', 'primary LD3 row')
            add(model, 'AMED-Plugin (sigma_max 80, start t=1/81)', n, adm_vals(d, keys_like(d, rf'grid_amed_N{n}_s\d+{T}')), 'last iterate', 'mid-block features, 2700 s cap')
            mk = 'sit' if d is sit else 'fdcn'
            add(model, 'DSS (trained by us)', n, adm_vals(d, [f'ctl_dssgrid_{mk}_N{n}{T}']), 'last iterate', 'official recipe, softmax dt, Euler-100 teacher')
            if d is sit:
                add(model, 'BezierFlow (trained by us)', n, adm_vals(d, [f'ctl_bezgrid_sit_N{n}{T}']), 'last iterate', 'official recipe')
                add(model, 'DSS (released)', n, adm_vals(d, [f'dss{n}{T}']), 'authors', 'released N5-10 only', expected=n >= 5)
                add(model, 'ours MMD free endpoint', n, adm_vals(d, [f'ctl_g1375c4_s_freeend_{p}N{n}_final{T}' for p in pre]), 'last iterate', 't_N learned', expected=n in (4, 6))
            else:
                add(model, 'DSS (released, FlowDCN-B search)', n, adm_vals(d, [f'ctl_dss_fix_released_N{n}{T}']), 'authors', 'released N5-10 only', expected=n >= 5)
            gsr = gs_sit if d is sit else gs_fd
            add(model, 'GS (trained by us)', n, [r['fid'] for r in gsr if r.get('nfe') == n and r.get('fid') is not None], 'final EMA', 'full 30k recipe, sigma_max 1e4', expected=n in (4, 6))

    for n in NS:
        add('EDM2-S 512', 'ours MMD', n, jl_vals(e2, [f'ours_mmdlast_N{n}_s{s}_final' for s in (123, 124, 125)]), 'last iterate')
        add('EDM2-S 512', 'ours MMD', n, jl_vals(e2, [f'ours_mmdlast_N{n}_s{s}_ema' for s in (123, 124, 125)]), 'EMA 0.95')
        add('EDM2-S 512', 'ours MMD mb64 + cosine lr', n, jl_vals(e2, [f'ours_mb64cos_N{n}_s{s}_final' for s in (123, 124, 125)]), 'last iterate', expected=n in (4, 6))
        add('EDM2-S 512', 'ours MMD free endpoint', n, jl_vals(e2, [f'ours_freeend_N{n}_s{s}_final' for s in (123, 124, 125)]), 'last iterate', 'sigma_N learned', expected=n in (4, 6))
        add('EDM2-S 512', 'ours MMD, endpoint set to 0.035 (no retrain)', n, jl_vals(e2, [f'ours_mmdlast_N{n}_s{s}_end035' for s in (123, 124, 125)]), 'last iterate', expected=n in (4, 6))
        add('EDM2-S 512', 'GAS full recipe', n, jl_vals(e2, [f'gas_A_N{n}']), 'final EMA')
        add('EDM2-S 512', 'GS full recipe', n, jl_vals(e2, [f'gs_A_N{n}']), 'final EMA')
        add('EDM2-S 512', 'DSS fixed, full recipe', n, jl_vals(e2, [f'dssfix_A_N{n}']), 'last iterate', 'softmax dt')
        add('EDM2-S 512', 'DSS fixed, equal budget', n, jl_vals(e2, [f'dssfix_B_N{n}']), 'last iterate', 'softmax dt')
        for arm in ('dpmpp3m_poly7', 'unipc3_poly7'):
            vals = [r['fid'] for r in e2 if r.get('method') == f'{arm}_smin035' and r.get('nfe') == n]
            add('EDM2-S 512', f'{arm} sigma_min 0.035', n, vals, 'classical', expected=n in (4, 6))
    for n in (4, 6):
        add('EDM CIFAR-10', 'GS trained through our port', n, jl_vals(ec, [f'gs_port_N{n}']), 'final EMA', 'released 4.413 / 2.551')

    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%MZ')
    out = [f'# Live results grid (auto, consolidated/scripts/grid_live.py, {now})', '',
           'FID: ADM FID-50k (SiT, FlowDCN), EDM2 FID-50k, EDM fid.py (CIFAR). mean +- sd over seeds.', '',
           '| model | method | N | FID | n_seeds | rule | status | notes |', '|---|---|---|---|---|---|---|---|']
    out += [f'| {m} | {me} | {n} | {c} | {k} | {ru} | {s} | {no} |' for m, me, n, c, k, ru, s, no in rows]
    open(f'{R}/consolidated/grid_live.md', 'w').write('\n'.join(out) + '\n')
    print(sum(r[4] > 0 for r in rows), 'of', len(rows), 'cells filled', now)


if __name__ == '__main__':
    main()
