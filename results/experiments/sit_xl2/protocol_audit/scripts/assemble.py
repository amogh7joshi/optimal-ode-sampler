"""Explain the FID gap: same samples scored under the old protocol (10k vs 10k ADM images) and the published one (vs ADM full-train mu/sigma, 10k and 50k)."""
import glob
import json

import numpy as np
import torch

from audit_common import OUT, adm_stats, fid_feats, frechet, inception_feats, inception_score
from sit_common import adm_images


def main():
    files = sorted(glob.glob(f'{OUT}/feats/unipc3_N20_shard*.npz'))
    pool = [np.load(f)['pool'] for f in files]
    logits = np.concatenate([np.load(f)['logits'] for f in files])
    mu, sigma = adm_stats()
    ref_pool, _ = inception_feats(torch.from_numpy(adm_images()).permute(0, 3, 1, 2))
    res = dict(n_shards=len(files),
               old_protocol_fid10k_vs_10k_adm_images=fid_feats(pool[0], ref_pool.mean(0), np.cov(ref_pool, rowvar=False)),
               fid10k_vs_adm_train_stats=[fid_feats(p, mu, sigma) for p in pool],
               fid_all_vs_adm_train_stats=fid_feats(np.concatenate(pool), mu, sigma),
               adm_10k_images_vs_adm_train_stats=frechet(ref_pool.mean(0), np.cov(ref_pool, rowvar=False), mu, sigma),
               inception_score_all=inception_score(logits))
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(f'{OUT}/fid_protocol.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
