"""E8 held-out J and table: EDM2 N4 seed 123, design batch 8 / 32 (FINAL B reused) / 128. CLI: heldout | table."""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1]
OC = A.parents[2]
FO = OC / 'final_ours' / 'edm2'
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
CELLS = {8: (A / 'controls', 'E8_mb8_N4_s123'), 32: (FO / 'controls', 'finB_N4_s123'), 128: (A / 'controls', 'E8_mb128_N4_s123')}


def heldout():
    import torch
    import structure as st
    ctx = st.oc.load_ctx(st.DEV)
    test = st.de.load_split(ctx, str(st.oc.REFS), 'test')
    bank = st.de.patch_bank(ctx, str(st.oc.REFS))
    out = {}
    for mb, (cd, nm) in CELLS.items():
        f = cd / f'{nm}_ema.json'
        if not f.exists():
            continue
        p = json.load(open(f))
        a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=st.DEV) for k in ('a', 'B', 'tau'))

        class Fx:
            def rollout(self, ctx, noise, labels):
                return st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, a, B, tau)

        out[str(mb)] = dict(heldout_J=st.evaluate(ctx, Fx(), test, bank, [], patch=True)['mmd'], n_test=len(test[0]))
        print(mb, out[str(mb)], flush=True)
    json.dump(out, open(A / 'heldout_J.json', 'w'), indent=1)


def table():
    rows = {}
    for f in (FO / 'results.jsonl', A / 'results.jsonl'):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                rows[r['method']] = r
    hj = json.load(open(A / 'heldout_J.json')) if (A / 'heldout_J.json').exists() else {}
    L = ['E8 ensemble size, EDM2-S N4 seed 123, recipe B (mmd_patch), EMA iterate, same 1500 s wall. J x1e-4 (mmd_patch). mb=32 is FINAL B finB_N4_s123 (reused).', '| design batch | iters | grad path | train J val_best | train J last logged | held-out J | FID-50k | FD-DINOv2 | control |', '|---|---|---|---|---|---|---|---|---|']
    out = {}
    for mb, (cd, nm) in CELLS.items():
        c = json.load(open(cd / f'{nm}.json')) if (cd / f'{nm}.json').exists() else None
        r, h = rows.get(f'ours_{nm}_ema_50k', {}), hj.get(str(mb), {})
        g = '-' if c is None else ('chunked exact (chunk %d)' % c['grad_chunk'] if c.get('grad_chunk') else 'direct')
        v = lambda x: '-' if x is None else f'{x * 1e4:.3f}'
        out[mb] = dict(iters=c and c['iters'], grad_path=g, val_best=c and c['val_best'], val_last=c and c['log'][-1][2], heldout_J=h.get('heldout_J'), fid=r.get('fid'), fd_dinov2=r.get('fd_dinov2'), control=str(cd / f'{nm}_ema.json'))
        o = out[mb]
        L.append(f"| {mb} | {o['iters']} | {g} | {v(o['val_best'])} | {v(o['val_last'])} | {v(o['heldout_J'])} | {'-' if o['fid'] is None else format(o['fid'], '.3f')} | {'-' if o['fd_dinov2'] is None else format(o['fd_dinov2'], '.2f')} | {o['control']} |")
    json.dump(out, open(A / 'results.json', 'w'), indent=1)
    (A / 'README.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    {'heldout': heldout, 'table': table}[sys.argv[1]]()
