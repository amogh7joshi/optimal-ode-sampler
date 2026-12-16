"""E6 held-out J (EDM2) and tables for EDM2 + SiT. CLI: heldout_edm2 | table."""
import json
import os
import sys
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parents[1]
OC = A.parents[2]
FO = OC / 'final_ours'
os.environ['FF_OUT_DIR'] = str(A / 'sit')
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
sys.path.insert(0, str(OC / 'sit_xl2' / 'final_ours' / 'scripts'))
SEEDS = (123, 124, 125)
ARMS = ('E6a', 'E6b', 'E6c')
LAB = {'finB': 'FINAL B (learn a, B, a_N)', 'E6a': '(a) learn a + a_N, B = DDIM(a)', 'E6b': '(b) learn a + a_N, B = AB3(a)', 'E6c': '(c) learn B only, default grid + endpoint', 'tc_mmdfix': '(d) learn a_1..a_N-1 + B, a_N fixed (termcost mmdfix)'}


class Fixed:
    def __init__(self, a, B, tau):
        self.a, self.B, self.tau = a, B, tau

    def rollout(self, ctx, noise, labels):
        return self.st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, self.a, self.B, self.tau)


def heldout_edm2():
    import torch
    import structure as st
    Fixed.st = st
    ctx = st.oc.load_ctx(st.DEV)
    test = st.de.load_split(ctx, str(st.oc.REFS), 'test')
    bank = st.de.patch_bank(ctx, str(st.oc.REFS))
    out = {}
    for arm in ARMS:
        for s in SEEDS:
            p = json.load(open(A / 'edm2' / 'controls' / f'{arm}_N4_s{s}_ema.json'))
            a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=st.DEV) for k in ('a', 'B', 'tau'))
            J = st.evaluate(ctx, Fixed(a, B, tau), test, bank, [], patch=True)['mmd']
            out[f'{p["method"]}_50k'] = dict(heldout_J=J, objective='mmd_patch', arm=arm, n=4, seed=s, variant='ema', n_test=len(test[0]))
            print(arm, s, J, flush=True)
    json.dump(out, open(A / 'edm2' / 'heldout_J.json', 'w'), indent=1)


def edm2_rows():
    rows = {}
    for f in (FO / 'edm2' / 'results.jsonl', FO / 'edm2' / 'termcost' / 'results.jsonl', A / 'edm2' / 'results.jsonl'):
        if f.exists():
            for l in open(f):
                if l.strip():
                    r = json.loads(l)
                    rows[r['method']] = r
    hj = {}
    for f in (FO / 'edm2' / 'heldout_J.json', FO / 'edm2' / 'termcost' / 'heldout_J.json', A / 'edm2' / 'heldout_J.json'):
        if f.exists():
            hj.update(json.load(open(f)))
    out = {}
    for pre in LAB:
        cd = FO / 'edm2' / 'controls' if pre == 'finB' else FO / 'edm2' / 'termcost' / 'controls' if pre == 'tc_mmdfix' else A / 'edm2' / 'controls'
        for s in SEEDS:
            nm = f'{pre}_N4_s{s}'
            r, h = rows.get(f'ours_{nm}_ema_50k', {}), hj.get(f'ours_{nm}_ema_50k', {})
            c = json.load(open(cd / f'{nm}.json')) if (cd / f'{nm}.json').exists() else {}
            e = json.load(open(cd / f'{nm}_ema.json')) if (cd / f'{nm}_ema.json').exists() else {}
            out[(pre, s)] = dict(fid=r.get('fid'), fd_dinov2=r.get('fd_dinov2'), heldout_J=h.get('heldout_J'), val_best=c.get('val_best'), iters=c.get('iters'), a_N=e['a'][-1] if e else None, control=str(cd / f'{nm}_ema.json'))
    return out


def sit_rows():
    import final_flow as ff
    res = {}
    for pre in LAB:
        for s in SEEDS:
            tag = {'finB': '', 'tc_mmdfix': 'mmdfix'}.get(pre, pre)
            nm = f'B{tag}_N4_s{s}' if pre != 'finB' else f'B_N4_s{s}'
            base = FO / 'sit' if pre == 'finB' else FO / 'sit' / 'termcost' if pre == 'tc_mmdfix' else A / 'sit'
            c = f'{nm}_ema'
            files = [base / 'feats_adm' / f'{c}_eval_shard{k}.npz' for k in range(5)]
            fid = None
            if pre == 'finB' and (base / 'results_50k.json').exists():
                fid = json.load(open(base / 'results_50k.json')).get(c, {}).get('fid')
            elif all(f.exists() for f in files):
                fid = ff.score_files(files)['fid']
            if pre == 'tc_mmdfix' and (base / 'results.json').exists():
                fid = json.load(open(base / 'results.json')).get(c, {}).get('fid', fid)
            dj = base / 'results_50k_dino.json'
            fd = json.load(open(dj)).get(c, {}).get('fd_dinov2') if dj.exists() else None
            hp = base / ('heldout_J.json' if pre == 'finB' else f'heldout_J{tag}.json')
            hj = json.load(open(hp)).get(c, {}).get('heldout_J') if hp.exists() else None
            cp = base / 'controls' / f'{nm}.json'
            ctl = json.load(open(cp)) if cp.exists() else {}
            ep = base / 'controls' / f'{c}.json'
            res[(pre, s)] = dict(fid=fid, fd_dinov2=fd, heldout_J=hj, val_best=ctl.get('val_best'), iters=ctl.get('iters'), a_N=json.load(open(ep))['a_N'] if ep.exists() else None, control=str(ep))
    return res


def fmt(v, p=3, sc=1.0):
    return '-' if v is None else f'{v * sc:.{p}f}'


def ms(vals, p=3, sc=1.0):
    v = [x for x in vals if x is not None]
    return f'{np.mean(v) * sc:.{p}f} +- {np.std(v) * sc:.{p}f} (n={len(v)})' if v else '-'


def table():
    ff = None
    import final_flow as ff  # noqa: F811
    ff.merge_dino('sit')
    L = ['E6 which control matters, N4, EMA iterate, recipe B (mmd_patch cost), seeds 123/124/125. Held-out J = mmd_patch on the 1000 test noises (x1e-4). Train J = val-split J at best iterate (x1e-4).']
    out = {}
    for model, rows in (('EDM2-S', edm2_rows()), ('SiT-XL/2', sit_rows())):
        out[model] = {f'{k[0]}_s{k[1]}': v for k, v in rows.items()}
        L += ['', f'### {model}', '| arm | FID-50k | FD-DINOv2 | held-out J | train J (val best) | iters | a_N |', '|---|---|---|---|---|---|---|']
        for pre in LAB:
            r = [rows[(pre, s)] for s in SEEDS]
            L.append(f"| {LAB[pre]} | {ms([x['fid'] for x in r])} | {ms([x['fd_dinov2'] for x in r], 2)} | {ms([x['heldout_J'] for x in r], 3, 1e4)} | {ms([x['val_best'] for x in r], 3, 1e4)} | {ms([x['iters'] for x in r], 0)} | {ms([x['a_N'] for x in r], 5)} |")
        L += ['', '| arm | seed | FID-50k | FD-DINOv2 | held-out J x1e4 | train J x1e4 | iters | a_N | control |', '|---|---|---|---|---|---|---|---|---|']
        for pre in LAB:
            for s in SEEDS:
                x = rows[(pre, s)]
                L.append(f"| {LAB[pre]} | {s} | {fmt(x['fid'])} | {fmt(x['fd_dinov2'], 2)} | {fmt(x['heldout_J'], 3, 1e4)} | {fmt(x['val_best'], 3, 1e4)} | {x['iters']} | {fmt(x['a_N'], 5)} | {x['control']} |")
    json.dump(out, open(A / 'results.json', 'w'), indent=1)
    (A / 'README.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    {'heldout_edm2': heldout_edm2, 'table': table}[sys.argv[1]]()
