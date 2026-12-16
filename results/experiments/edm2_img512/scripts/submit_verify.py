"""Submits the EDM2 audit: convergence shards (NFE 20/32, 4 baselines x 4 shards, packed) + merges, adherence (10k/arm, packed), panels, final summary."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_cons as sc  # noqa: E402

X, XR, S, PY = sc.X, sc.XR, sc.S, sc.PY
V = f'{XR}/verify'
sc.CAP_MIN = 29.0
smoke = [json.loads(l) for l in open(X / 'logs' / 'verify_smoke.log') if l.startswith('{"arm"')]
S4 = (smoke[0]['total_s'] - 14) / smoke[0]['n'] * 1000
TEACHER_S1K = 142 + 8
ids = []
conv, merges, mids = [], [], []
for arm in ['euler_poly7', 'ipndm_poly7', 'dpmpp3m_poly7', 'unipc3_poly7']:
    for nfe in (20, 32):
        fs = [f'{XR}/feats/{arm}_n{nfe}_s{i}.npz' for i in range(4)]
        for i in range(4):
            conv.append((f'{PY} {S}/solvers_edm2.py shard --arm {arm} --nfe {nfe} --shard {i} --nshards 4 --out {fs[i]}', sc.shard_min(nfe), []))
        merges.append(f'{PY} {S}/solvers_edm2.py merge --arm {arm} --nfe {nfe} --feats {" ".join(fs)}')
cids = sc.pack(conv, 'ver_conv', ids)
cm = sc.sbatch('ver_conv_merge', 20, ' ; '.join(merges), cids, gpu=False)
ids.append(cm)

def adh(arm, nfe, start, n, tag):
    return f'{PY} {S}/verify_edm2.py adh --arm {arm} --start {start} --n {n} --out {XR}/verify/tmp/adh_{arm}_{tag}.npz'

def adh_min(arm, nfe, n):
    return (TEACHER_S1K if nfe is None else S4 * (1.73 * nfe + 29) / (1.73 * 4 + 29)) * n / 1000 / 60

T = lambda k: ('teacher_heun63', None, 2500 * k, 2500, f's{k}')
jobs = [[T(0), T(1), ('ours_mmd_N4', 4, 0, 10000, 'a')], [T(2), T(3), ('ours_mse_N4', 4, 0, 10000, 'a')],
        [('gits_ipndm_N4', 4, 0, 10000, 'a'), ('gits_ipndm_N6', 6, 0, 10000, 'a')],
        [('ours_mmd_N6', 6, 0, 10000, 'a'), ('ipndm_poly7_N6', 6, 0, 10000, 'a')]]
aids = []
for k, job in enumerate(jobs):
    mins = sum(adh_min(a, nfe, n) for a, nfe, st, n, tg in job) + (3 if k == 3 else 0)
    wall = math.ceil(1.3 * mins + 2)
    assert wall <= 40, (k, mins, wall)
    cmds = [adh(a, nfe, st, n, tg) for a, nfe, st, n, tg in job]
    if k == 3:
        arms = 'teacher_heun63,ours_mmd_N4,ours_mse_N4,gits_ipndm_N4,ipndm_poly7_N4,euler_poly7_N4,ours_mmd_N6,gits_ipndm_N6'
        cmds.append(f'{PY} {S}/verify_edm2.py panel --arms {arms} --out {XR}/verify/panel')
    aids.append(sc.sbatch(f'ver_adh_{k}', wall, ' ; '.join(cmds)))
ids += aids
ids.append(sc.sbatch('ver_final', 10, f'{PY} {S}/verify_edm2.py final', aids + [cm], gpu=False))
print(' '.join(ids))
(X / 'logs' / 'verify_jobs.txt').write_text(' '.join(ids) + '\n')
