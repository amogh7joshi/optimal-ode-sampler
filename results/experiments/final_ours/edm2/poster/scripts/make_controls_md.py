import json, numpy as np
from pathlib import Path
OUT = Path('final_ours/edm2')
res = {}
for l in open(OUT / 'results.jsonl'):
    r = json.loads(l); res[r['method']] = r['fid']
L = ['# EDM2-S guid-fid, FINAL B (A4no2 tableau, cost mmd_patch) controls, ema iterate', '',
     'Tableau (structure.py, unit noise z, F_j = guided D(u_j; tau_j) the denoised x0-prediction in latent space):',
     '- u_k = a_k z + sum_{j<k} B_kj F_j  (network input at step k, k=0..N-1, sigma fed to the net = tau_k)',
     '- y = u_N = a_N z + sum_{j<N} B_Nj F_j  (final latent, sigma_N = a_N is free, init 0.002)',
     '- a_0 = 80, tau_k = a_k (c3), row sums sum_j B_kj = 1 - a_k/80 (c1) (a_k/80 is the weight on the initial noise state, the B_kj weights the earlier denoised F_j)',
     '- Euler/DDIM special case: B_kk-1 = 1 - s_k/s_{k-1}, rows decay by r = s_k/s_{k-1}: u_{k+1} = (s_{k+1}/s_k) u_k + (1 - s_{k+1}/s_k) F_k',
     '- each step re-forms u_{k+1} from z and all previous F_j with weights B_{k+1,j} (full history, no per-step increment form)', '']
for n in (4, 6):
    fids = {s: res[f'ours_finB_N{n}_s{s}_ema_50k'] for s in (123, 124, 125)}
    med = sorted(fids, key=fids.get)[1]
    for s in (123, 124, 125):
        p = json.load(open(OUT / 'controls' / f'finB_N{n}_s{s}_ema.json'))
        a, B, tau = np.array(p['a']), np.array(p['B']), np.array(p['tau'])
        L += [f'## N={n} seed {s}  FID-50k (ema) = {fids[s]:.3f}' + ('  <-- MEDIAN seed' if s == med else ''), '',
              'a_0..a_N (sigma grid): ' + ', '.join(f'{v:.6g}' for v in a), '',
              'tau_0..tau_{N-1}: ' + ', '.join(f'{v:.6g}' for v in tau), '',
              f'B ({n+1} x {n}, row k = weights of F_0..F_{n-1} in u_k; last row = final y):', '```']
        L += [' '.join(f'{v:11.6f}' for v in row) for row in B]
        L += ['```', f'row sums: ' + ', '.join(f'{v:.6f}' for v in B.sum(1)) + '  (= 1 - a_k/80)', '']
Path('final_ours/edm2/poster/controls.md').write_text('\n'.join(L))
