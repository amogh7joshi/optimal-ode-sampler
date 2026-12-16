"""Phase B summary: latest FID per (method, nfe) from results.jsonl; 'ours' per (objective, N) = init with the lowest raw validation objective (never FID)."""
import glob
import json
import os

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAM = 10.0


def val_score(c):
    r = c['val_best_raw']
    return r.get('mse', 0.0) * (c['objective'] != 'mmd') + (LAM if c['objective'] == 'mse_mmd' else 1.0) * r.get('mmd', 0.0) * (c['objective'] != 'mse')


fid = {}
for l in open(f'{E}/results.jsonl'):
    r = json.loads(l)
    fid[(r['method'], r['nfe'])] = r['fid']
ctl = [json.load(open(p)) for p in glob.glob(f'{E}/controls/*.json')]
table = {}
for c in ctl:
    key = (c['objective'], c['n'])
    if key not in table or val_score(c) < val_score(table[key]):
        table[key] = c
rows = []
for (obj, n), c in sorted(table.items()):
    rows.append(dict(method=f'ours_{obj}', nfe=n, fid=fid.get((f"ctl_{c['name']}", n)), init=c['init'], gpu_min=round(c['gpu_min_total'], 1), n_params=c['n_params']))
for (m, n), f in sorted(fid.items()):
    if not m.startswith('ctl_'):
        rows.append(dict(method=m, nfe=n, fid=f))
json.dump(rows, open(f'{E}/readout/summary.json', 'w'), indent=1)
for r in rows:
    if r['method'].startswith('ours'):
        print(r)
