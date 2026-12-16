"""Assemble one row per evaluated sampler arm (FID / IS / precision / recall from bench/scores.json, design metadata from controlled/controls)
into dashboard/results.json as {rows, meta} for the live results dashboard. Re-run after each batch finishes."""
import json
import os
import re

ROOT = 'sit_xl2'
OBJ = {'mse': 'MSE only (equal budget)', 'mmdT': 'teacher MMD only', 'mmdR': 'real MMD only', 'msemmdR': 'MSE + real MMD',
       'traj': 'trajectory (DSS-style)', 'trajmmdT': 'trajectory + teacher MMD', 'mseadv': 'MSE + adversarial (GAS-style)',
       'adv': 'adversarial only (GAS-style)'}
FAMILY = {'ours2': '2-velocity', 'ours3': '3-velocity', 'dss': 'full history (DSS form)', 'tonly': 'timesteps only (Euler weights)',
          'wonly': 'weights only (uniform timesteps)'}


def describe(arm):
    """Map a bench arm name to (group, label, family, objective, lam, nfe, seed, controls file)."""
    a = re.sub(r'_cfg1\.5$', '', arm)
    m = re.match(r'(euler|ab2|unipc3)_N(\d+)$', a)
    if m:
        return 'baseline', {'euler': 'Euler', 'ab2': 'AB2', 'unipc3': 'UniPC-3'}[m[1]], 'hand-derived', 'none', None, int(m[2]), None, None
    m = re.match(r'dss(\d+)$', a)
    if m:
        return 'baseline', 'DSS (published)', 'full history (DSS form)', 'DSS recipe', None, int(m[1]), None, None
    m = re.match(r'dss(\d+)_cfg1\.375(ch4)?$', arm)
    if m:
        return 'reproduction', 'DSS published, guidance 1.375, ' + ('4 channels' if m[2] else '3 channels'), 'full history (DSS form)', 'DSS recipe', None, int(m[1]), None, None
    m = re.match(r'ours(2|3)(lam10)?_N(\d+)$', a)
    if m:
        return 'early', f'early {m[1]}-velocity design, 256 noises' + (' + distribution' if m[2] else ''), FAMILY['ours' + m[1]], 'MSE + teacher MMD' if m[2] else 'MSE', 10.0 if m[2] else 0.0, int(m[3]), 30, None
    m = re.match(r'ctl_(ours2|ours3|dss|tonly|wonly)_N(\d+)_(fid|dist)$', a)
    if m:
        fam, n, st = m[1], int(m[2]), m[3]
        group = 'ablation' if fam in ('tonly', 'wonly') else 'family'
        obj = 'MSE' if st == 'fid' else 'MSE + teacher MMD'
        return group, f'{FAMILY[fam]}, {obj}', FAMILY[fam], obj, 0.0 if st == 'fid' else 10.0, n, 30, f'{fam}_N{n}_{st}'
    m = re.match(r'ctl_obj_(\w+?)_N(\d+)$', a)
    if m:
        return 'objective', OBJ[m[1]], FAMILY['ours3'], OBJ[m[1]], None, int(m[2]), 30, f'obj_{m[1]}_N{m[2]}'
    m = re.match(r'ctl_lam([\d.]+)_N(\d+)$', a)
    if m:
        return 'lambda', f'MSE + teacher MMD, lambda {m[1]}', FAMILY['ours3'], 'MSE + teacher MMD', float(m[1]), int(m[2]), 30, f'lam{m[1]}_N{m[2]}'
    m = re.match(r'ctl_e_mmdT_N(\d+)$', a)
    if m:
        return 'objective', 'teacher MMD only, from Euler (40 min)', FAMILY['ours3'], 'teacher MMD only', None, int(m[1]), 30, f'e_mmdT_N{m[1]}'
    m = re.match(r'ctl_dssrel_(fid|dist|mmd)_N(\d+)$', a)
    if m:
        obj = {'fid': 'MSE', 'dist': 'MSE + teacher MMD', 'mmd': 'teacher MMD only'}[m[1]]
        return 'dss_improve', f'DSS published + {obj}', 'full history (DSS form)', obj, {'fid': 0.0, 'dist': 10.0, 'mmd': None}[m[1]], int(m[2]), 30, f'dssrel_{m[1]}_N{m[2]}'
    m = re.match(r'ctl_s(\d+)_(mse|dist)_N(\d+)$', a)
    if m:
        obj = 'MSE only (equal budget)' if m[2] == 'mse' else 'MSE + teacher MMD'
        return 'seed', obj, FAMILY['ours3'], obj, 0.0 if m[2] == 'mse' else 10.0, int(m[3]), int(m[1]), f's{m[1]}_{m[2]}_N{m[3]}'
    return None


def main():
    scores = json.load(open(f'{ROOT}/bench/scores.json'))
    rows = []
    for arm, s in sorted(scores.items()):
        d = describe(arm)
        if d is None:
            continue
        group, label, family, objective, lam, nfe, seed, ctl = d
        row = dict(arm=arm, group=group, label=label, family=family, objective=objective, lam=lam, nfe=nfe, seed=seed,
                   fid10k=s.get('fid10k'), fid50k=s.get('fid50k'), is10k=s.get('is10k'), is50k=s.get('is50k'),
                   precision10k=s.get('precision10k'), recall10k=s.get('recall10k'), test_mse=None, test_mmd_teacher=None,
                   test_mmd_real=None, n_params=None, calib_noises=None, timesteps=None)
        path = f'{ROOT}/controlled/controls/{ctl}.json' if ctl else None
        if path and os.path.exists(path):
            c = json.load(open(path))
            row.update(test_mse=c.get('test_mse'), n_params=c.get('n_params'), calib_noises=c.get('calib_noises', 1000),
                       test_mmd_teacher=(c.get('test_mmd') or {}).get('teacher'), test_mmd_real=(c.get('test_mmd') or {}).get('real'),
                       timesteps=' '.join(f'{t:.3f}' for t in [0.0] + list(__import__('itertools').accumulate(c['dt']))[:-1]))
        rows.append(row)
    audit = json.load(open(f'{ROOT}/protocol_audit/fid_protocol.json'))
    rows.append(dict(arm='near_exact_reference', group='reference', label='near-exact sampler (UniPC-3, 20 steps)', family='hand-derived',
                     objective='none', lam=None, nfe=20, seed=None, fid10k=None, fid50k=audit['fid_all_vs_adm_train_stats'],
                     is10k=None, is50k=audit['inception_score_all'], precision10k=None, recall10k=None, test_mse=None,
                     test_mmd_teacher=None, test_mmd_real=None, n_params=0, calib_noises=0, timesteps=None))
    code = open(__file__).read()
    meta = [dict(label='build_rows.py', value=code, type='code', lang='python'),
            dict(label='Inputs', value='bench/scores.json, controlled/controls/*.json, protocol_audit/fid_protocol.json'),
            dict(label='Protocol', value='SiT-XL/2 ImageNet-256, guidance 1.5 (3 channels), FID vs ADM full-train statistics; '
                                         'FID-10k = first 10k of the 50k balanced set (noise seed 20)')]
    json.dump(dict(rows=rows, meta=meta), open(f'{ROOT}/dashboard/results.json', 'w'), indent=0)
    print(len(rows), 'rows')


if __name__ == '__main__':
    main()
