"""E10 EDM2-S guid-fid N4 s123 EMA controls vs the Heun-32 reference in Inception pool3 space, same 5000 held-out noises/labels (E3 seeds 6000000-6004999; random labels from the seed, as generate_images.py).
Sets: ref (E3 cache, Heun 32 / 63 NFE), mmd_free (FINAL B finB_N4_s123_ema), mse_fixed (tc_msefix), mse_free (tc_msefree), mmd_fixed (tc_mmdfix). Features: EDM2 FID detector (Inception-v3 pool3, 2048-D) on decoded uint8 images.
CLI: feats | report."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import linalg

R = Path('.')
E10 = R / 'final_ours' / 'analysis' / 'E10'
sys.path.insert(0, str(R / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402

ec, gi, cm, dnnlib = st.ec, st.oc.gi, st.ec.cm, st.ec.dnnlib
SEED0, NS = 6000000, 5000
CTL = R / 'final_ours' / 'edm2' / 'controls'
TC = R / 'final_ours' / 'edm2' / 'termcost' / 'controls'
SETS = dict(ref=None, mmd_free=CTL / 'finB_N4_s123_ema.json', mse_fixed=TC / 'tc_msefix_N4_s123_ema.json', mse_free=TC / 'tc_msefree_N4_s123_ema.json', mmd_fixed=TC / 'tc_mmdfix_N4_s123_ema.json')
NPNG = 8


def tab_hook(path):
    p = json.load(open(path))
    a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
    return lambda net, noise, labels, gnet, guidance, randn_like: st.tab_rollout(net, gnet, guidance, noise, labels, a, B, tau)


def feats():
    ctx = st.oc.load_ctx(dino=False)
    det = dnnlib.util.construct_class_by_name(**cm.metric_specs['fid'].detector_kwargs)
    seeds = list(range(SEED0, SEED0 + NS))
    cache = torch.load(R / 'final_ours' / 'analysis' / 'E3' / 'cache' / 'edm2_ref_shard0of2.pt')
    assert cache['seeds'] == seeds
    out, labels, pngs = [], None, {}
    for name, path in SETS.items():
        F, L = [], []
        for i in range(0, NS, 32):
            s = seeds[i:i + 32]
            if path is None:
                lat = cache['ref'][i:i + 32].cuda()
                _, lab = ec.sample(lambda net, noise, labels, gnet, guidance, randn_like: noise, ctx['net'], ctx['gnet'], s, ctx['w'])
            else:
                lat, lab = ec.sample(tab_hook(path), ctx['net'], ctx['gnet'], s, ctx['w'])
            img = ec.decode(ctx['encoder'], lat)
            with torch.no_grad():
                F.append(det(img.cuda()).float().cpu())
            L.append(lab.argmax(1).cpu())
            if i == 0:
                pngs[name] = img[:NPNG].permute(0, 2, 3, 1).cpu().numpy()
        f, lab = torch.cat(F), torch.cat(L)
        labels = lab if labels is None else labels
        assert torch.equal(labels, lab)
        out.append(f.numpy())
        print(name, f.shape, flush=True)
    np.savez(E10 / 'feats.npz', feats=np.stack(out).astype(np.float16), names=np.array(list(SETS)), seeds=np.array(seeds), noise_index=np.arange(NS), labels=labels.numpy(),
             detector='EDM2 FID detector (Inception-v3 pool3, 2048-D, cm.metric_specs fid)', reference='EDM2 Heun 32 steps (63 NFE), edm_sampler; E3 cache shard0of2')
    (E10 / 'png').mkdir(exist_ok=True)
    for j in range(NPNG):
        Image.fromarray(np.concatenate([pngs[n][j] for n in SETS], axis=1)).save(E10 / 'png' / f'seed{seeds[j]}_class{int(labels[j])}_{"-".join(SETS)}.png')


def fid(x, y):
    m1, m2, c1, c2 = x.mean(0), y.mean(0), np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    s, _ = linalg.sqrtm(c1.dot(c2), disp=False)
    return float(((m1 - m2) ** 2).sum() + np.trace(c1) + np.trace(c2) - 2 * np.trace(s.real))


def knn_radii(x, k):
    d = torch.cdist(x, x)
    return d.kthvalue(k + 1, dim=1).values


def report():
    z = np.load(E10 / 'feats.npz')
    names = list(z['names'])
    F = z['feats'].astype(np.float64)
    ref = F[0]
    rt = torch.tensor(ref, dtype=torch.float32, device='cuda')
    rr = knn_radii(rt, 5)
    res = {}
    for j, n in enumerate(names[1:], 1):
        g = F[j]
        gt = torch.tensor(g, dtype=torch.float32, device='cuda')
        pd = np.linalg.norm(g - ref, axis=1)
        d = torch.cdist(gt, rt)
        top = d.topk(5, dim=1, largest=False).indices.cpu()
        idx = torch.arange(len(g))
        gr = knn_radii(gt, 5)
        res[n] = dict(paired_mean=float(pd.mean()), paired_median=float(np.median(pd)), retrieval_top1=float((top[:, 0] == idx).float().mean()), retrieval_top5=float((top == idx[:, None]).any(1).float().mean()),
                      fid_5k=fid(g, ref), trace_ratio=float(np.trace(np.cov(g, rowvar=False)) / np.trace(np.cov(ref, rowvar=False))), mean_diff_norm=float(np.linalg.norm(g.mean(0) - ref.mean(0))),
                      precision_k5=float((d <= rr[None, :]).any(1).float().mean()), recall_k5=float((d.T <= gr[None, :]).any(1).float().mean()))
        print(n, res[n], flush=True)
    json.dump(res, open(E10 / 'results.json', 'w'), indent=1)
    L = ['# E10: EDM2-S guid-fid N4 s123 EMA controls vs Heun-32 reference, Inception pool3 (2048-D), 5000 shared noises (seeds 6000000-6004999)', '',
         '| set | paired dist mean | paired dist median | retrieval top-1 | retrieval top-5 | FID-5k vs ref | trace(Cov)/trace(Cov_ref) | ||mean - mean_ref|| | precision k=5 | recall k=5 |', '|---|---|---|---|---|---|---|---|---|---|']
    for n, r in res.items():
        L.append(f"| {n} | {r['paired_mean']:.3f} | {r['paired_median']:.3f} | {r['retrieval_top1']:.4f} | {r['retrieval_top5']:.4f} | {r['fid_5k']:.3f} | {r['trace_ratio']:.4f} | {r['mean_diff_norm']:.4f} | {r['precision_k5']:.4f} | {r['recall_k5']:.4f} |")
    L += ['', 'feats.npz: feats float16 [5, 5000, 2048] in order ' + ', '.join(names) + '; seeds, noise_index, labels. png/: 8 strips, columns in the same order.']
    (E10 / 'README.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    feats() if sys.argv[1] == 'feats' else report()
