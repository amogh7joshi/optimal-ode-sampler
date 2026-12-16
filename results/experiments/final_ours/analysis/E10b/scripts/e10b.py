"""E10b: E10 in the EDM2 latent space. Final latents u_N (4x64x64 -> 16384-D, fp32) of ref (E3 Heun-32 cache) and the 4 EDM2 N4 s123 EMA controls on seeds 6000000-6004999;
paired L2, retrieval top-1/5, trace ratio, mean offset, k-NN precision/recall (k=5) vs ref; PCA fitted on the reference latents (centred on the ref mean): top-2 / top-50 projections; latent FD-50 (Frechet distance in the top-50 reference-PCA space)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

R = Path('.')
E10B = R / 'final_ours' / 'analysis' / 'E10b'
sys.path.insert(0, str(R / 'final_ours' / 'analysis' / 'E10' / 'scripts'))
import e10  # noqa: E402

st, ec = e10.st, e10.ec


def latents():
    ctx = st.oc.load_ctx(dino=False)
    seeds = list(range(e10.SEED0, e10.SEED0 + e10.NS))
    cache = torch.load(R / 'final_ours' / 'analysis' / 'E3' / 'cache' / 'edm2_ref_shard0of2.pt')
    assert cache['seeds'] == seeds
    out = [cache['ref'].float().flatten(1)]
    for name, path in list(e10.SETS.items())[1:]:
        out.append(torch.cat([ec.sample(e10.tab_hook(path), ctx['net'], ctx['gnet'], seeds[i:i + 32], ctx['w'])[0].float().cpu() for i in range(0, e10.NS, 32)]).flatten(1))
        print(name, out[-1].shape, flush=True)
    return torch.stack(out)


def frechet(x, y):
    m1, m2, c1, c2 = x.mean(0), y.mean(0), np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    s, _ = linalg.sqrtm(c1.dot(c2), disp=False)
    return float(((m1 - m2) ** 2).sum() + np.trace(c1) + np.trace(c2) - 2 * np.trace(s.real))


def main():
    E10B.mkdir(parents=True, exist_ok=True)
    X = latents().cuda()
    names = list(e10.SETS)
    ref = X[0]
    rr = e10.knn_radii(ref, 5)
    mu = ref.mean(0)
    _, S, V = torch.linalg.svd(ref - mu, full_matrices=False)
    evr = (S ** 2 / (S ** 2).sum()).cpu().numpy()
    P50 = torch.stack([(x - mu) @ V[:50].T for x in X]).cpu().numpy()
    res = dict(pca=dict(fit='reference latents only, centred on the reference mean', pc1_evr=float(evr[0]), pc2_evr=float(evr[1]), top50_evr_sum=float(evr[:50].sum())))
    tr_ref = float(ref.var(0, unbiased=True).sum())
    pl2 = []
    for j, n in enumerate(names[1:], 1):
        g = X[j]
        d = torch.cdist(g, ref)
        top = d.topk(5, dim=1, largest=False).indices.cpu()
        idx = torch.arange(len(g))
        pd = (g - ref).norm(dim=1)
        pl2.append(pd.cpu().numpy().astype(np.float32))
        gr = e10.knn_radii(g, 5)
        res[n] = dict(paired_l2_mean=float(pd.mean()), paired_l2_median=float(pd.median()), retrieval_top1=float((top[:, 0] == idx).float().mean()), retrieval_top5=float((top == idx[:, None]).any(1).float().mean()),
                      trace_ratio=float(g.var(0, unbiased=True).sum()) / tr_ref, mean_diff_norm=float((g.mean(0) - mu).norm()),
                      precision_k5=float((d <= rr[None, :]).any(1).float().mean()), recall_k5=float((d.T <= gr[None, :]).any(1).float().mean()),
                      latent_fd50=frechet(P50[j].astype(np.float64), P50[0].astype(np.float64)))
        print(n, res[n], flush=True)
    np.savez(E10B / 'proj.npz', names=np.array(names), top2=P50[:, :, :2].astype(np.float32), top50=P50.astype(np.float32), pc_evr=evr[:50].astype(np.float32), pc1_evr=evr[0], pc2_evr=evr[1],
             seeds=np.arange(e10.SEED0, e10.SEED0 + e10.NS))
    np.save(E10B / 'paired_l2.npy', np.stack(pl2))
    json.dump(res, open(E10B / 'results.json', 'w'), indent=1)
    L = ['# E10b: EDM2-S guid-fid N4 s123 EMA controls vs Heun-32 reference in the EDM2 latent space (u_N, 4x64x64 -> 16384-D, fp32), 5000 shared noises (seeds 6000000-6004999)', '',
         f"PCA fitted on the 5000 reference latents (centred on the ref mean): PC1 EVR {evr[0]:.4f}, PC2 EVR {evr[1]:.4f}, top-50 EVR sum {evr[:50].sum():.4f}. latent FD-50 = Frechet distance in the top-50 reference-PCA space (stand-in for the full 16384-D FD).", '',
         '| set | paired L2 mean | paired L2 median | retrieval top-1 | retrieval top-5 | trace(Cov)/trace(Cov_ref) | ||mean - mean_ref|| | precision k=5 | recall k=5 | latent FD-50 |', '|---|---|---|---|---|---|---|---|---|---|']
    for n in names[1:]:
        r = res[n]
        L.append(f"| {n} | {r['paired_l2_mean']:.3f} | {r['paired_l2_median']:.3f} | {r['retrieval_top1']:.4f} | {r['retrieval_top5']:.4f} | {r['trace_ratio']:.4f} | {r['mean_diff_norm']:.4f} | {r['precision_k5']:.4f} | {r['recall_k5']:.4f} | {r['latent_fd50']:.3f} |")
    L += ['', 'proj.npz: names (ref, mmd_free, mse_fixed, mse_free, mmd_fixed), top2 [5, 5000, 2], top50 [5, 5000, 50] float32, pc_evr (top 50), pc1_evr, pc2_evr, seeds.']
    (E10B / 'README.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
