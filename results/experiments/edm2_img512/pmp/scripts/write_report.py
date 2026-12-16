"""Writes pmp/free_endpoint.md from the free-endpoint runs, the fixed-late-endpoint evals and the classical sigma_min 0.035 rows."""
import json
from pathlib import Path

import numpy as np

PMP = Path(__file__).resolve().parents[1]
X = PMP.parent
SIT = X.parent / 'sit_xl2'
SEEDS = [123, 124, 125]
PRE = {123: '', 124: 'sd2_', 125: 'sd3_'}


def edm2_rows():
    rows = {}
    for line in open(X / 'results.jsonl'):
        r = json.loads(line)
        rows[(r.get('method'), r.get('nfe'))] = r
    return rows


def fmt(v):
    return 'n/a' if v is None else f'{v:.3f}'


def cell(rows, method, n, key):
    r = rows.get((method, n))
    return None if r is None else r[key]


def mean_sd(vals):
    v = [x for x in vals if x is not None]
    return 'n/a' if not v else f'{np.mean(v):.3f} +- {np.std(v):.3f} (n={len(v)})'


def edm2_free(rows, out):
    out.append('## EDM2 free endpoint (sigma_N learned, init 0.002; last iterate)\n')
    out.append('| N | seed | learned sigma_N | FID free | FID headline | FD-DINOv2 free | FD-DINOv2 headline |\n|---|---|---|---|---|---|---|')
    for n in (4, 6):
        f, h = [], []
        for sd in SEEDS:
            c = json.load(open(X / 'controls' / f'freeend_N{n}_s{sd}_final.json')) if (X / 'controls' / f'freeend_N{n}_s{sd}_final.json').exists() else None
            m_f, m_h = f'ours_freeend_N{n}_s{sd}_final', f'ours_mmdlast_N{n}_s{sd}_final'
            out.append(f"| {n} | {sd} | {fmt(None if c is None else c['sigmas'][-1])} | {fmt(cell(rows, m_f, n, 'fid'))} | {fmt(cell(rows, m_h, n, 'fid'))} | {fmt(cell(rows, m_f, n, 'fd_dinov2'))} | {fmt(cell(rows, m_h, n, 'fd_dinov2'))} |")
            f.append(cell(rows, m_f, n, 'fid'))
            h.append(cell(rows, m_h, n, 'fid'))
        out.append(f'| {n} | mean | | {mean_sd(f)} | {mean_sd(h)} | | |')


def sit_free(out):
    allp = json.load(open(SIT / 'adm_eval' / 'scores_adm_all.json'))
    out.append('\n## SiT-XL/2 free endpoint (t_N learned, t_N = 1 - exp(u), init 1/1.002 = EDM sigma 0.002; last iterate, ADM FID-50k)\n')
    out.append('| N | seed | learned t_N | sigma equiv (1-t)/t | FID free | FID headline |\n|---|---|---|---|---|---|')
    for n in (4, 6):
        for sd in SEEDS:
            p = SIT / 'controlled' / 'controls' / f'g1375c4_s_freeend_{PRE[sd]}N{n}_final.json'
            t = json.load(open(p))['t_end'] if p.exists() else None
            kf = f'ctl_g1375c4_s_freeend_{PRE[sd]}N{n}_final_cfg1.375ch4'
            kh = f'ctl_g1375c4_s_mmdlast_{PRE[sd]}N{n}_final_cfg1.375ch4'
            out.append(f"| {n} | {sd} | {'n/a' if t is None else f'{t:.5f}'} | {'n/a' if t is None else f'{(1 - t) / t:.4g}'} | {fmt(allp.get(kf, {}).get('fid'))} | {fmt(allp.get(kh, {}).get('fid'))} |")


def fixed_end(rows, out):
    out.append('\n## 3a. EDM2 headline last iterate with only sigma_N set to 0.035 (no retraining)\n')
    out.append('| N | seed | FID end035 | FID 0.002 | FD-DINOv2 end035 | FD-DINOv2 0.002 |\n|---|---|---|---|---|---|')
    for n in (4, 6):
        for sd in SEEDS:
            a, b = f'ours_mmdlast_N{n}_s{sd}_end035', f'ours_mmdlast_N{n}_s{sd}_final'
            out.append(f"| {n} | {sd} | {fmt(cell(rows, a, n, 'fid'))} | {fmt(cell(rows, b, n, 'fid'))} | {fmt(cell(rows, a, n, 'fd_dinov2'))} | {fmt(cell(rows, b, n, 'fd_dinov2'))} |")


def classical(rows, out):
    out.append('\n## 3b. Classical solvers (poly7 grid), sigma_min 0.035 vs 0.002\n')
    out.append('| arm | N | FID 0.035 | FID 0.002 | FD-DINOv2 0.035 | FD-DINOv2 0.002 |\n|---|---|---|---|---|---|')
    for arm in ('dpmpp3m_poly7', 'unipc3_poly7'):
        for n in (4, 6):
            a = f'{arm}_smin035'
            out.append(f"| {arm} | {n} | {fmt(cell(rows, a, n, 'fid'))} | {fmt(cell(rows, arm, n, 'fid'))} | {fmt(cell(rows, a, n, 'fd_dinov2'))} | {fmt(cell(rows, arm, n, 'fd_dinov2'))} |")


def main():
    rows = edm2_rows()
    out = ['# Free-endpoint verification (section R)\n', 'Missing cells (n/a) = job did not finish before the 15:30Z Dec 10 deadline.\n']
    edm2_free(rows, out)
    sit_free(out)
    fixed_end(rows, out)
    classical(rows, out)
    (PMP / 'free_endpoint.md').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
