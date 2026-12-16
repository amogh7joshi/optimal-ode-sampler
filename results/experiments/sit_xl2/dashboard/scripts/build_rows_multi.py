"""Extend dashboard/results.json (SiT torch-fidelity rows from build_rows.py) with SiT ADM-evaluator rows (3 guidance settings),
EDM CIFAR-10 and EDM2 ImageNet-512 rows. Every row carries model, guidance, evaluator, method, method_kind, objective, nfe, fid, sfid, IS,
precision, recall, fd_dinov2, gpu_min, notes. Run from the repo root: python3 <this file>."""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_rows  # noqa: E402
import build_rows_phase1 as p1  # noqa: E402

OC = '.'
S = f'{OC}/sit_xl2'
SIT = 'SiT-XL/2 ImageNet-256'
GUID = {'cfg1.375ch4': 'CFG 1.375 (all 4 channels)', 'cfg1.5': 'CFG 1.5 (3 channels)', 'cfg1ch4': 'no guidance'}
CLASSICAL = {'euler': 'Euler', 'ab2': 'AB2', 'ab3': 'AB3', 'ab4': 'AB4', 'heun': 'Heun', 'midpoint': 'Midpoint', 'dpmpp2m': 'DPM-Solver++(2M), uniform-t grid', 'dpmpp2m_lsnr': 'DPM-Solver++(2M), logSNR grid', 'unipc3': 'UniPC-3'}
OBJN = {'mse': 'MSE', 'msemmd': 'MSE + MMD', 'mmd': 'MMD only'}
OLD = {'fid': 'MSE', 'dist': 'MSE + MMD'}


def row(**kw):
    base = dict(model=None, guidance=None, evaluator=None, method=None, method_kind=None, objective=None, nfe=None, fid=None, sfid=None,
                IS=None, precision=None, recall=None, fd_dinov2=None, gpu_min=None, notes='')
    base.update(kw)
    return base


def gpu_min_sit(ctl):
    path = f'{S}/controlled/controls/{ctl}.json'
    if ctl and os.path.exists(path):
        b = json.load(open(path)).get('budget_s')
        return b / 60 if b else None
    return None


def sit_adm_rows():
    rows = []
    for arm, s in sorted(json.load(open(f'{S}/adm_eval/scores_adm_all.json')).items()):
        if '_pop21' in arm or re.search(r'_sd[23]_N', arm):
            continue
        m = re.match(r'(.+)_(cfg1\.375ch4|cfg1\.5|cfg1ch4)$', arm)
        name, g = m[1], m[2]
        kw = dict(arm=f'adm:{arm}', model=SIT, guidance=GUID[g], evaluator='ADM official (50k)', fid=s['fid'], sfid=s['sfid'], IS=s['IS'],
                  precision=s['precision'], recall=s['recall'], label=name)
        c = re.match(r'(.+)_N(\d+)$', name)
        if c and c[1] in CLASSICAL:
            rows.append(row(**kw, method=CLASSICAL[c[1]], method_kind='classical', objective='none', nfe=int(c[2])))
            continue
        d = re.match(r'dss(\d+)$', name)
        if d:
            rows.append(row(**kw, method='DSS (released coefficients)', method_kind='learned baseline', objective='DSS recipe', nfe=int(d[1])))
            continue
        v = re.match(r'vab(\d)_on_(.+)_N(\d+)(?:_dist)?$', name)
        if v:
            rows.append(row(**kw, method=f'Variable-step AB{v[1]} on learned timesteps ({v[2]})', method_kind='ours', objective='ablation', nfe=int(v[3]),
                            notes='ablation: variable-step Adams-Bashforth on our learned timesteps'))
            continue
        o = re.match(r'ctl_(g1375c4|g15c3|nocfg)_s_(mse|msemmd|mmd)_N(\d+)$', name)
        if o:
            rows.append(row(**kw, method=f'Ours ({OBJN[o[2]]}, from scratch, equal budget)', method_kind='ours', objective=OBJN[o[2]], nfe=int(o[3]),
                            gpu_min=30.0, notes='single stage from Euler, 1800 s design, no warm start'))
            continue
        o = re.match(r'ctl_(g1375c4|g15c3|nocfg)_(mse|msemmd|mmd)_N(\d+)$', name)
        if o:
            rows.append(row(**kw, method=f'Ours ({OBJN[o[2]]})', method_kind='ours', objective=OBJN[o[2]], nfe=int(o[3]), gpu_min=gpu_min_sit(f'{o[1]}_{o[2]}_N{o[3]}')))
            continue
        o = re.match(r'ctl_ours3_N(\d+)_(fid|dist)$', name)
        if o:
            rows.append(row(**kw, method=f'Ours ({OLD[o[2]]})', method_kind='ours', objective=OLD[o[2]], nfe=int(o[1]), gpu_min=gpu_min_sit(f'ours3_N{o[1]}_{o[2]}')))
            continue
        o = re.match(r'ctl_e_mmdT_N(\d+)$', name)
        if o:
            rows.append(row(**kw, method='Ours (MMD only)', method_kind='ours', objective='MMD only', nfe=int(o[1]), gpu_min=gpu_min_sit(f'e_mmdT_N{o[1]}'),
                            notes='older run, initialised from Euler'))
            continue
        print('skipped unrecognised arm', arm)
    return rows


def edm_cifar_rows():
    latest = {}
    for line in open(f'{OC}/edm_cifar/results.jsonl'):
        r = json.loads(line)
        latest[(r['method'], r['nfe'])] = r
    summ = {(r['method'], r['nfe']): r for r in json.load(open(f'{OC}/edm_cifar/readout/summary.json'))}
    learned = {'GITS', 'LD3', 'BezierFlow', 'AMED-Solver', 'AMED-Plugin-iPNDM', 'GS', 'GAS', 'DPM-Solver-v3'}
    rows = []
    for (meth, nfe), s in sorted(summ.items()):
        if meth.startswith('ours_'):
            kind, obj = 'ours', {'ours_mse': 'MSE', 'ours_mmd': 'MMD only', 'ours_mse_mmd': 'MSE + MMD'}[meth]
            name = f'Ours ({obj}), val-selected'
            note = f"init {s.get('init')}"
        else:
            r = latest.get((meth, nfe), s)
            kind, obj = ('learned baseline' if meth in learned else 'classical'), 'none'
            name = meth.replace('_afs', ' + AFS')
            note = r.get('notes', '') or ''
            if meth in ('GAS', 'GS'):
                note = (note + '; ' if note else '') + 'seeds 50000-99999'
            if r.get('afs') or meth.endswith('_afs'):
                note = (note + '; ' if note else '') + 'AFS (analytic first step)'
        rows.append(row(arm=f'edm:{meth}:{nfe}', label=name, model='EDM CIFAR-10 (VP, unconditional)', guidance='not applicable', evaluator='EDM fid.py (50k)',
                        method=name, method_kind=kind, objective=obj, nfe=nfe, fid=s['fid'], gpu_min=s.get('gpu_min'), notes=note))
    return rows


def edm2_rows():
    rows = []
    for line in open(f'{OC}/edm2_img512/results.jsonl'):
        r = json.loads(line)
        g = 'guidance tuned for FID' if r['preset'].endswith('fid') else 'guidance tuned for FD-DINOv2'
        rows.append(row(arm=f"edm2:{r['preset']}", label=r['preset'], model='EDM2-S ImageNet-512', guidance=g, evaluator='EDM2 official (50k)',
                        method='EDM2 sampler (reproduction)', method_kind='classical', objective='none', nfe=r['nfe'], fid=r['results']['fid'],
                        fd_dinov2=r['results']['fd_dinov2'], notes='reproduction row, ' + str(r['steps']) + ' steps'))
    return rows


def main():
    build_rows.main()
    path = f'{S}/dashboard/results.json'
    d = json.load(open(path))
    for r in d['rows']:
        r.update(model=SIT, guidance=GUID['cfg1.5'], evaluator='torch-fidelity (screening)', method=r.get('label'), fid=r.get('fid50k'),
                 sfid=None, IS=r.get('is50k'), method_kind=('classical' if r.get('family') == 'hand-derived' else 'learned baseline' if r.get('group') in ('baseline', 'reproduction') else 'ours' if r.get('group') != 'reference' else 'classical'), precision=r.get('precision10k'), recall=r.get('recall10k'), fd_dinov2=None, gpu_min=None, notes='')
    new = sit_adm_rows() + edm_cifar_rows() + p1.edm2_rows() + p1.flowdcn_rows() + p1.seed_pop_rows() + p1.fidelity_rows()
    for r in d['rows'] + new:
        r.setdefault('view', 'main')
    new += p1.analytic_rows()
    d['rows'] += new
    d['meta'] = [m for m in d['meta'] if m['label'] != 'build_rows.py'] + [
        dict(label='build_rows.py', value=open(f'{HERE}/build_rows.py').read(), type='code', lang='python'),
        dict(label='build_rows_multi.py', value=open(__file__).read(), type='code', lang='python'),
        dict(label='build_rows_phase1.py', value=open(f'{HERE}/build_rows_phase1.py').read(), type='code', lang='python'),
        dict(label='Inputs (multi-model)', value='sit_xl2/adm_eval/scores_adm_all.json, edm_cifar/results.jsonl + readout/summary.json, edm2_img512/results.jsonl')]
    json.dump(d, open(path, 'w'), indent=0)
    import collections
    print(len(d['rows']), collections.Counter((r['view'], r['model'], r['guidance'], r['evaluator']) for r in d['rows']))


if __name__ == '__main__':
    main()
