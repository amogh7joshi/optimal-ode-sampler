"""FID (vs ADM full-train mu/sigma) and IS for every arm with saved features: FID-10k on shard 0, FID-50k when all 5 shards exist."""
import glob
import json
import os
import re
import sys

sys.path.insert(0, 'sit_xl2/protocol_audit/scripts')

import numpy as np
import torch

from audit_common import adm_stats, fid_feats, inception_feats, inception_score
from sit_common import ROOT, adm_images

OUT = f'{ROOT}/bench'


def real_pool():
    """Inception pool features of the 10k ADM real images (cached); None when no GPU is available to compute them."""
    path = f'{OUT}/real_feats.npz'
    if not os.path.exists(path):
        if not torch.cuda.is_available():
            return None
        pool, _ = inception_feats(torch.from_numpy(adm_images()).permute(0, 3, 1, 2))
        np.savez(path, pool=pool)
    return np.load(path)['pool']


DEV_PR = 'cuda' if torch.cuda.is_available() else 'cpu'


def knn_radii(f, k=3, chunk=1000):
    r = []
    for i in range(0, len(f), chunk):
        r.append(torch.cdist(f[i:i + chunk], f).kthvalue(k + 1, dim=1).values)
    return torch.cat(r)


def coverage(a, b, rb, chunk=1000):
    """Fraction of rows of a inside at least one k-NN ball of b."""
    hit = []
    for i in range(0, len(a), chunk):
        hit.append((torch.cdist(a[i:i + chunk], b) <= rb[None]).any(1))
    return float(torch.cat(hit).float().mean())


def precision_recall(gen, real, k=3):
    """Improved precision / recall (Kynkaanniemi et al. 2019), k = 3, on Inception pool features."""
    g, r = torch.from_numpy(gen).float().to(DEV_PR), torch.from_numpy(real).float().to(DEV_PR)
    return coverage(g, r, knn_radii(r, k)), coverage(r, g, knn_radii(g, k))


def main():
    mu, sigma = adm_stats()
    real = real_pool()
    groups = {}
    for f in glob.glob(f'{OUT}/feats/*_shard*.npz'):
        groups.setdefault(re.sub(r'_shard\d+\.npz$', '', os.path.basename(f)), []).append(f)
    path = f'{OUT}/scores.json'
    old = json.load(open(path)) if os.path.exists(path) else {}
    res = {}
    for arm, files in sorted(groups.items()):
        files = sorted(files)
        stamp = [[os.path.basename(f), os.path.getmtime(f)] for f in files]
        if arm in old and old[arm].get('stamp') == stamp and (real is None or 'precision10k' in old[arm] or not any(f.endswith('_shard0.npz') for f in files)):
            res[arm] = old[arm]
            continue
        r = {'stamp': stamp}
        s0 = [f for f in files if f.endswith('_shard0.npz')]
        if s0:
            z = np.load(s0[0])
            r['fid10k'] = fid_feats(z['pool'], mu, sigma)
            r['is10k'] = inception_score(z['logits'])
            if real is not None:
                r['precision10k'], r['recall10k'] = precision_recall(z['pool'], real)
        if len(files) == 5:
            pool = np.concatenate([np.load(f)['pool'] for f in files])
            r['fid50k'] = fid_feats(pool, mu, sigma)
            r['is50k'] = inception_score(np.concatenate([np.load(f)['logits'] for f in files]))
        res[arm] = r
        print(arm, {k: round(v, 3) for k, v in r.items() if k != 'stamp'}, flush=True)
        json.dump(res | {a: v for a, v in old.items() if a not in res and a in groups}, open(path, 'w'), indent=1)
    json.dump(res, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main()
