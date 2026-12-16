"""E5: variable-step order-condition residuals of the learned FINAL B tableaux (EMA, seeds 123-125, all N) vs Adams-Bashforth on the same grid. CPU only.
Convention (derived from the tableau u_k = a_k z + sum_{j<k} B_kj F_j, F_k = D(u_k; tau_k = a_k), y = a_N z + sum_j B_Nj F_j): q_k = u_k / a_k, s_k = 1 / a_k,
then q_{k+1} - q_k = sum_{j<=k} c_kj F_j with c_kj = B_{k+1,j}/a_{k+1} - B_{kj}/a_k (B_kk = 0), i.e. the tableau integrates dq/ds = D with nodes s_j (DDIM = Euler in (q, s))."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

R = Path('.')
OUT = R / 'final_ours' / 'analysis' / 'E5'
SETS = dict(edm2=(R / 'final_ours/edm2/controls', 'finB_N*_s*_ema.json'), sit=(R / 'final_ours/sit/controls', 'B_N*_s*_ema.json'), fdcn=(R / 'final_ours/flowdcn/controls', 'B_N*_s*_ema.json'))
MS = (0, 1, 2, 3)


def step_weights(a, B):
    """Per-step multistep weights c[k, j] (k = 0..N-1, j <= k) and the nodes s_j = 1/a_j, j = 0..N."""
    n = B.shape[1]
    s = 1.0 / a
    q = B / a[:, None]
    c = np.zeros((n, n))
    for k in range(n):
        for j in range(k + 1):
            c[k, j] = q[k + 1, j] - (q[k, j] if j < k else 0.0)
    return c, s


def ab_weights(s, k, order):
    """Variable-step Adams-Bashforth: integral over [s_k, s_{k+1}] of the Lagrange interpolant through the last min(order, k+1) nodes."""
    idx = list(range(max(0, k - order + 1), k + 1))
    h = s[k + 1] - s[k]
    x = (s[idx] - s[k]) / h
    V = np.vander(x, len(idx), increasing=True).T
    rhs = np.array([1.0 / (m + 1) for m in range(len(idx))])
    w = np.zeros(len(s) - 1)
    w[idx] = np.linalg.solve(V, rhs) * h
    return w


def residuals(cw, s, nodes=None):
    """r[k, m] = sum_j (c_kj / h_k) x_kj^m - 1/(m+1), x_kj = (node_j - node_k) / (node_{k+1} - node_k); nodes default s."""
    nodes = s if nodes is None else nodes
    n = cw.shape[0]
    r = np.zeros((n, len(MS)))
    for k in range(n):
        h = s[k + 1] - s[k]
        x = (nodes[:k + 1] - nodes[k]) / (nodes[k + 1] - nodes[k])
        for i, m in enumerate(MS):
            r[k, i] = np.sum(cw[k, :k + 1] / h * x ** m) - 1.0 / (m + 1)
    return r


def summarize(r):
    return dict(per_step=r.tolist(), max_abs=np.abs(r).max(0).tolist(), mean_abs=np.abs(r).mean(0).tolist())


def main():
    out = {}
    for model, (d, pat) in SETS.items():
        for f in sorted(glob.glob(str(d / pat))):
            p = json.load(open(f))
            a, B = np.array(p['a'], dtype=np.float64), np.array(p['B'], dtype=np.float64)
            n = B.shape[1]
            assert len(a) == n + 1 and B.shape == (n + 1, n)
            cw, s = step_weights(a, B)
            cell = dict(model=model, n=n, control=f, a=a.tolist(), s=s.tolist(), row_sum_err=float(np.abs(B.sum(1)[:-1] - (1 - a[:-1] / a[0])).max()),
                        learned=summarize(residuals(cw, s)), c=cw.tolist())
            for o in (1, 2, 3, 4):
                cell[f'ab{o}'] = summarize(residuals(np.stack([ab_weights(s, k, o) for k in range(n)]), s))
            if model in ('sit', 'fdcn'):
                t = s / (1 + s)
                cell['flow_t_nodes'] = dict(learned=summarize(residuals(cw, s, nodes=t)), ab3=summarize(residuals(np.stack([ab_weights(s, k, 3) for k in range(n)]), s, nodes=t)))
            out[f'{model}_{Path(f).stem}'] = cell
    json.dump(out, open(OUT / 'results.json', 'w'))
    lines = ['| model | N | seed | learned max abs r_m (m=0..3) | AB3 max abs r_m | AB4 max abs r_m |', '|---|---|---|---|---|---|']
    for k, c in out.items():
        fmt = lambda v: ' / '.join(f'{x:.3g}' for x in v)
        lines.append(f"| {c['model']} | {c['n']} | {k.rsplit('_s', 1)[1].split('_')[0]} | {fmt(c['learned']['max_abs'])} | {fmt(c['ab3']['max_abs'])} | {fmt(c['ab4']['max_abs'])} |")
    (OUT / 'summary_table.md').write_text('\n'.join(lines) + '\n')
    print(len(out), 'cells', flush=True)


if __name__ == '__main__':
    sys.exit(main())
