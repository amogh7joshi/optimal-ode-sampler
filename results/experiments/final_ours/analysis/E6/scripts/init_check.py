"""Init check (report only): E6 arms' initial tableau and rollout vs the FINAL B init (DDIM on the default grid), grad finite. CLI: edm2 | sit."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

A = Path(__file__).resolve().parents[1]
OC = A.parents[2]
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
sys.path.insert(0, str(OC / 'sit_xl2' / 'final_ours' / 'scripts'))


def edm2():
    import structure as st
    ctx = st.oc.load_ctx(st.DEV)
    cal = st.de.load_split(ctx, str(st.oc.REFS), 'calib')
    bank = st.de.patch_bank(ctx, str(st.oc.REFS))
    noise, labels = cal[0][:16], cal[1][:16]
    res = {}
    for n in (4, 6):
        base = st.make_arm(ctx, 'A4no2', n)
        tb = base.tableau()
        with torch.no_grad():
            yb = st.batched(lambda z, l: base.rollout(ctx, z, l), noise, labels)
        for arm in st.E6:
            T = st.make_arm(ctx, arm, n)
            ta = T.tableau()
            with torch.no_grad():
                ya = st.batched(lambda z, l: T.rollout(ctx, z, l), noise, labels)
            T.rollout(ctx, noise[:4], labels[:4], grad=True)
            loss = st.oc.mmd2(ctx['feat'](T.rollout(ctx, noise[:4], labels[:4], grad=True), grad=True, chunk=2, patch=True), bank)
            loss.backward()
            r = dict(tableau_maxabs_vs_finalB_init=max(float(np.abs(x - y).max()) for x, y in zip(ta, tb)), rollout_rel_vs_finalB_init=st.rel(ya, yb), a_N=float(ta[0][-1]), n_free=T.n_free, n_free_finalB=base.n_free,
                     c1_rowsum_residual=float(np.abs(ta[1].sum(1)[1:] - (1 - ta[0][1:] / ta[0][0])).max()), n_params=len(T.params), grads_finite=all(bool(torch.isfinite(p.grad).all()) for p in T.params), grad_norms=[float(p.grad.norm()) for p in T.params])
            res[f'{arm}_N{n}'] = r
            print(arm, n, json.dumps(r), flush=True)
    cal_n, cal_l = cal[0][:32], cal[1][:32]
    base = st.make_arm(ctx, 'A4no2', 4)
    base.params[0].grad = base.params[1].grad = None
    J1 = st.oc.mmd2(ctx['feat'](base.rollout(ctx, cal_n, cal_l, grad=True), grad=True, chunk=2, patch=True), bank)
    J1.backward()
    g1 = torch.cat([p.grad.flatten() for p in base.params])
    for p in base.params:
        p.grad = None
    J2 = st.chunked_grad_loss(ctx, base, cal_n, cal_l, bank, True, 1.0, 8)
    g2 = torch.cat([p.grad.flatten() for p in base.params])
    res['chunked_vs_direct_mb32'] = dict(J_direct=float(J1), J_chunked=float(J2), grad_rel_diff=float((g1 - g2).norm() / g1.norm()))
    print(json.dumps(res['chunked_vs_direct_mb32']), flush=True)
    json.dump(res, open(A / 'edm2_init_check.json', 'w'), indent=1)


def sit():
    import final_flow as ff
    net, vel = ff.load_net('sit')
    vae, dino = ff.sc.load_vae(), ff.load_dino()
    val = ff.load_split('sit', 'val', 123)
    z, y = val['noise'][:16].to(ff.DEV), val['y'][:16].to(ff.DEV)
    bank = ff.load_bank('sit', 'B')
    res = {}
    for n in (4, 6):
        base = ff.Tableau(*ff.euler_tableau(n))
        with torch.no_grad():
            yb = ff.tab_rollout(vel, net, z, y, *base.build())
        for arm, kw in dict(E6a=dict(bmode=1), E6b=dict(bmode=3), E6c=dict(freeze_grid=True)).items():
            T = ff.Tableau(*ff.euler_tableau(n), **kw)
            with torch.no_grad():
                ya = ff.tab_rollout(vel, net, z, y, *T.build())
            tb, ta = base.export(), T.export()
            ff.mmd2(ff.feats('B', vae, dino, ff.tab_rollout(vel, net, z[:4], y[:4], *T.build(), grad=True), True), bank).backward()
            a, Bm = np.array(ta['a']), np.array(ta['B'])
            r = dict(tableau_maxabs_vs_finalB_init=max(float(np.abs(np.array(ta[k]) - np.array(tb[k])).max()) for k in ('a', 'B', 'tau')), rollout_rel_vs_finalB_init=ff.rel(ya, yb), a_N=ta['a_N'], n_free=T.n_free, n_free_finalB=base.n_free,
                     c1_rowsum_residual=float(np.abs(Bm.sum(1)[1:] - (1 - a[1:] / a[0])).max()), n_params=len(T.params), grads_finite=all(bool(torch.isfinite(p.grad).all()) for p in T.params), grad_norms=[float(p.grad.norm()) for p in T.params])
            res[f'{arm}_N{n}'] = r
            print(arm, n, json.dumps(r), flush=True)
    json.dump(res, open(A / 'sit_init_check.json', 'w'), indent=1)


if __name__ == '__main__':
    {'edm2': edm2, 'sit': sit}[sys.argv[1]]()
