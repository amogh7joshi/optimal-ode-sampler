"""Phase I rows: EDM2 full, FlowDCN, seed spread, population 1 vs 2, numerical fidelity, analytic tables. Missing arms are tolerated."""
import json
import os
import re

OC = '.'
S = f'{OC}/sit_xl2'
SIT = 'SiT-XL/2 ImageNet-256'
FDCN = 'FlowDCN-XL ImageNet-256'
EDM = 'EDM CIFAR-10 (VP, unconditional)'
EDM2 = 'EDM2-S ImageNet-512'
G1375 = 'CFG 1.375 (all 4 channels)'
ADM = 'ADM official (50k)'
CLASSICAL = {'euler': 'Euler', 'ab2': 'AB2', 'ab3': 'AB3', 'ab4': 'AB4', 'heun': 'Heun', 'midpoint': 'Midpoint', 'dpmpp2m': 'DPM-Solver++(2M), uniform-t grid', 'unipc3': 'UniPC-3'}
OBJN = {'mse': 'MSE', 'msemmd': 'MSE + MMD', 'mmd': 'MMD only', 'mmdxi': 'MMD only, with evaluation-time offsets'}


def row(**kw):
    base = dict(model=None, guidance=None, evaluator=None, method=None, method_kind=None, objective=None, nfe=None, fid=None, sfid=None,
                IS=None, precision=None, recall=None, fd_dinov2=None, gpu_min=None, notes='', view='main')
    base.update(kw)
    return base


def load_jsonl(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def latest_edm(path):
    out = {}
    for r in load_jsonl(path):
        out[(r['method'], r['nfe'])] = r
    return out


def control_min(path):
    if not os.path.exists(path):
        return None
    c = json.load(open(path))
    if c.get('gpu_min_total'):
        return c['gpu_min_total']
    return c['budget_s'] / 60 if c.get('budget_s') else None


def edm2_rows():
    rows = []
    for r in load_jsonl(f'{OC}/edm2_img512/results.jsonl'):
        if 'preset' in r and 'method' not in r:
            g = 'guidance tuned for FID' if r['preset'].endswith('fid') else 'guidance tuned for FD-DINOv2'
            rows.append(row(arm=f"edm2:{r['preset']}", label=r['preset'], model=EDM2, guidance=g, evaluator='EDM2 official (50k)', method='EDM2 sampler, 32 steps (reproduction)',
                            method_kind='classical', objective='none', nfe=r['nfe'], fid=r['results']['fid'], fd_dinov2=r['results']['fd_dinov2'], notes=f"{r['steps']} steps"))
            continue
        m = r['method']
        o = re.match(r'ours_(mse|mmd|mmdxi)_N(\d+)$', m)
        if o:
            name, kind, obj = f'Ours ({OBJN[o[1]]})', 'ours', OBJN[o[1]]
        elif m.startswith('gits'):
            name, kind, obj = 'GITS (iPNDM, our guided-teacher search)', 'learned baseline', 'GITS recipe'
        else:
            solver, sched = m.rsplit('_', 1)
            name = {'euler': 'Euler', 'ipndm': 'iPNDM', 'dpmpp2m': 'DPM-Solver++(2M)', 'dpmpp3m': 'DPM-Solver++(3M)', 'unipc3': 'UniPC-3', 'heun_ds': 'Heun (DS)', 'heun_edm': 'Heun (EDM)'}.get(m.rsplit('_', 1)[0], m) + f' ({sched} schedule)'
            kind, obj = 'classical', 'none'
        note = '; '.join(x for x in [r.get('notes'), r.get('schedule')] if x)
        rows.append(row(arm=f"edm2:{m}:{r['nfe']}", label=m, model=EDM2, guidance='guidance tuned for FID', evaluator='EDM2 official (50k)', method=name, method_kind=kind, objective=obj,
                        nfe=r['nfe'], fid=r['fid'], fd_dinov2=r.get('fd_dinov2'), gpu_min=r.get('gpu_min'), notes=note))
    return rows


def flowdcn_rows():
    path = f'{OC}/flowdcn/scores_adm.json'
    if not os.path.exists(path):
        return []
    rows = []
    for arm, s in sorted(json.load(open(path)).items()):
        m = re.match(r'(.+)_(cfg1\.375ch4)$', arm)
        if not m:
            continue
        name = m[1]
        kw = dict(arm=f'fdcn:{arm}', label=name, model=FDCN, guidance=G1375, evaluator=ADM, fid=s.get('fid'), sfid=s.get('sfid'), IS=s.get('IS'),
                  precision=s.get('precision'), recall=s.get('recall'))
        if name.endswith('_ss1000'):
            rows.append(row(**kw, method='Euler, 250 steps (reference)', method_kind='classical', objective='none', nfe=250, notes='reference sampler for the 250-step gate'))
            continue
        c = re.match(r'(.+)_N(\d+)$', name)
        n = int(c[2]) if c else None
        if c and c[1] in CLASSICAL:
            rows.append(row(**kw, method=CLASSICAL[c[1]], method_kind='classical', objective='none', nfe=n))
        elif c and (o := re.match(r'ctl_fdcn_(mse|mmd|mmdxi)$', c[1])):
            rows.append(row(**kw, method=f'Ours ({OBJN[o[1]]})', method_kind='ours', objective=OBJN[o[1]], nfe=n, gpu_min=control_min(f'{OC}/flowdcn/controlled/controls/fdcn_{o[1]}_N{n}.json')))
        elif c and c[1] == 'ctl_dss_fdcn':
            rows.append(row(**kw, method='DSS (our re-fit on FlowDCN)', method_kind='learned baseline', objective='DSS recipe', nfe=n, gpu_min=control_min(f'{OC}/flowdcn/controlled/controls/dss_fdcn_N{n}.json')))
        elif c and c[1] == 'ctl_bez_fdcn':
            rows.append(row(**kw, method='BezierFlow', method_kind='learned baseline', objective='BezierFlow recipe', nfe=n, gpu_min=control_min(f'{OC}/flowdcn/controlled/controls/bez_fdcn_N{n}.json')))
    return rows


def seed_pop_rows():
    rows = []
    sit = json.load(open(f'{S}/adm_eval/scores_adm_all.json'))
    sit_kw = dict(model=SIT, guidance=G1375, evaluator=ADM)
    for arm, s in sit.items():
        m = re.match(r'ctl_g1375c4_s_mmd(?:_(sd2|sd3))?_N(\d+)_cfg1\.375ch4$', arm)
        if m:
            rows.append(row(**sit_kw, view='seed', method='Ours (MMD only, from scratch)', method_kind='ours', nfe=int(m[2]), seed={None: 1, 'sd2': 2, 'sd3': 3}[m[1]], fid=s['fid']))
    pop_names = {'ctl_g1375c4_s_mmd': ('Ours (MMD only, from scratch)', 'ours'), 'ab3': ('AB3', 'classical'), 'unipc3': ('UniPC-3', 'classical')}
    for arm, s in sit.items():
        m = re.match(r'(.+?)_?N(\d+)_cfg1\.375ch4_pop21$', arm) or re.match(r'(dss)(\d+)_cfg1\.375ch4_pop21$', arm)
        if not m:
            continue
        key, n = m[1].rstrip('_'), int(m[2])
        name, kind = pop_names.get(key, ('DSS (released coefficients)', 'learned baseline') if key == 'dss' else (key, 'classical'))
        base = sit.get(arm.replace('_pop21', ''))
        if base is None:
            continue
        for pop, sc in ((1, base), (2, s)):
            rows.append(row(**sit_kw, view='pop', method=name, method_kind=kind, nfe=n, pop=pop, fid=sc['fid'], notes='population 2 = a second 50k set of noises'))
    edm_kw = dict(model=EDM, guidance='not applicable', evaluator='EDM fid.py (50k)')
    e1 = latest_edm(f'{OC}/edm_cifar/results.jsonl')
    for (meth, nfe), r in sorted(e1.items()):
        m = re.match(r'ctl_s_mmd(?:_(r2|r3))?_N(\d+)$', meth)
        if m:
            rows.append(row(**edm_kw, view='seed', method='Ours (MMD only, from scratch)', method_kind='ours', nfe=int(m[2]), seed={None: 1, 'r2': 2, 'r3': 3}[m[1]], fid=r['fid']))
    for (meth, nfe), r in sorted(latest_edm(f'{OC}/edm_cifar/results_pop2.jsonl').items()):
        if (meth, nfe) not in e1:
            continue
        name = 'Ours (MMD only, from scratch)' if meth.startswith('ctl_s_mmd') else meth.replace('_afs', ' + AFS')
        kind = 'ours' if meth.startswith('ctl_') else 'learned baseline' if meth in ('BezierFlow', 'GAS', 'GS', 'AMED-Plugin-iPNDM') else 'classical'
        for pop, sc in ((1, e1[(meth, nfe)]), (2, r)):
            rows.append(row(**edm_kw, view='pop', method=name, method_kind=kind, nfe=nfe, pop=pop, fid=sc['fid'], notes='population 2 = seeds 100000-149999' if pop == 2 else ''))
    return rows


def fid_label(key):
    c = re.match(r'(.+?)_?N(\d+)$', key) or re.match(r'(dss)(\d+)$', key)
    if not c:
        return None
    base, n = c[1].rstrip('_'), int(c[2])
    if base in CLASSICAL:
        return CLASSICAL[base], 'classical', n
    if base == 'dss':
        return 'DSS (released coefficients)', 'learned baseline', n
    if base in ('ipndm', 'dpmpp2m_lsnr'):
        return {'ipndm': 'iPNDM', 'dpmpp2m_lsnr': 'DPM-Solver++(2M), logSNR grid'}[base], 'classical', n
    o = re.match(r'ctl_(?:g1375c4_)?(s_)?(mse_mmd|msemmd|mse|mmd)(_ls)?$', base)
    if o:
        obj = {'mse_mmd': 'MSE + MMD', 'msemmd': 'MSE + MMD', 'mse': 'MSE', 'mmd': 'MMD only'}[o[2]]
        return f"Ours ({obj}{', least-squares final row' if o[3] else ''}{', from scratch' if o[1] else ''})", 'ours', n
    return None


def fidelity_rows():
    path = f'{OC}/consolidated/fidelity.json'
    if not os.path.exists(path):
        return []
    f = json.load(open(path))
    sit_fid = {a[:-len('_cfg1.375ch4')]: s['fid'] for a, s in json.load(open(f'{S}/adm_eval/scores_adm_all.json')).items() if a.endswith('_cfg1.375ch4')}
    edm_fid = {m: r['fid'] for (m, _), r in latest_edm(f'{OC}/edm_cifar/results.jsonl').items()}
    edm_fid = {f'{m}_N{n}': r['fid'] for (m, n), r in latest_edm(f'{OC}/edm_cifar/results.jsonl').items()}
    rows = []
    for fam, model, guid, ev, fids in (('sit_g1375c4', SIT, G1375, ADM, sit_fid), ('edm_cifar10', EDM, 'not applicable', 'EDM fid.py (50k)', edm_fid)):
        for key, v in f[fam].items():
            lab = fid_label(key)
            if not lab and fam == 'edm_cifar10' and (g := re.match(r'(.+?)_N(\d+)$', key)):
                lab = (g[1].replace('_afs', ' + AFS'), 'learned baseline' if g[1].split('_')[0] in ('GAS', 'GS', 'GITS', 'LD3', 'BezierFlow', 'AMED') else 'classical', int(g[2]))
            if lab:
                rows.append(row(model=model, guidance=guid, evaluator=ev, view='fid', method=lab[0], method_kind=lab[1], nfe=lab[2], mse=v['mse'], fid=fids.get(key),
                                notes=f"test MSE to the high-accuracy reference on {v['n_test']} held-out noises"))
    return rows


def fnum(v, d=3):
    return '–' if v is None else f'{v:.{d}f}'


def arow(section, header, cells):
    return row(view='analytic', section=section, header=header, cells=[str(c) for c in cells])


def analytic_rows():
    a = json.load(open(f'{OC}/analytic/results.json'))
    out = [arow('A', True, ['Model', 'Steps', 'Conditioning', 'Family', 'eta (calib)', 'eta (held-out)', 'MSE before', 'MSE after (calib)'])]
    for mk, mname in (('sit', 'SiT-XL/2, CFG 1.375'), ('edm', 'EDM CIFAR-10')):
        for nk, nv in a.get(mk, {}).items():
            if not (isinstance(nv, dict) and nk.startswith('N')):
                continue
            for cond, cv in nv.items():
                for fam, fv in cv.get('families', {}).items():
                    if not fam.endswith('+t'):
                        out.append(arow('A', False, [mname, nk[1:], cond, fam, fnum(fv.get('eta')), fnum(fv.get('test', {}).get('eta')), fnum(fv.get('mse_before'), 4), fnum(fv.get('mse_after'), 4)]))
    readme = open(f'{OC}/analytic/README.md').read()
    for i, ln in enumerate(x for x in readme.splitlines() if x.startswith('| ') and ('/init' in x or '/trained' in x or x.startswith('| run'))):
        out.append(arow('B', i == 0, [c.strip() for c in ln.strip('|').split('|')]))
    c = json.load(open(f'{OC}/analytic/results_c.json'))
    out.append(arow('C', True, ['Run', 'Method', 'Best val MSE', 'Test MSE', 'Seconds to best', 'Iterations']))
    for run, ms in c['table'].items():
        for meth, v in ms.items():
            if isinstance(v, dict) and 'best_val' in v:
                out.append(arow('C', False, [run, meth, fnum(v.get('best_val'), 4), fnum(v.get('test_mse', v.get('test_mse_json')), 4), fnum(v.get('best_t', v.get('t_best')), 0), v.get('iters', '')]))
    return out
