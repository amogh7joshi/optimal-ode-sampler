"""Merge the chunk files of one arm and append a row to sd15_coco/results.jsonl.
FID-30k: EDM/GAS fid.py statistics (float64 mean / unbiased covariance of Inception pool features) vs the LD3/GAS COCO_30k.npz reference.
CLIP score: mean of 100 * max(cos, 0), CLIP ViT-L/14, image vs its own caption.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.linalg

ROOT = Path(__file__).resolve().parent.parent


def fid_from_stats(mu, sigma, mu_ref, sigma_ref):
    m = np.square(mu - mu_ref).sum()
    s, _ = scipy.linalg.sqrtm(np.dot(sigma, sigma_ref), disp=False)
    return float(np.real(m + np.trace(sigma + sigma_ref - s * 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--runs', default=str(ROOT / 'runs'))
    ap.add_argument('--expect', type=int, default=30000)
    ap.add_argument('--results', default=str(ROOT / 'results.jsonl'))
    a = ap.parse_args()
    shards = sorted((Path(a.runs) / a.arm).glob('c*.npz'))
    d = [np.load(p) for p in shards]
    seeds = np.concatenate([x['seeds'] for x in d])
    assert len(seeds) == a.expect and len(np.unique(seeds)) == a.expect, 'expected %d unique seeds, got %d' % (a.expect, len(np.unique(seeds)))
    inc = np.concatenate([x['inception'] for x in d]).astype(np.float64)
    clip = np.concatenate([x['clip'] for x in d]).astype(np.float64)
    mu, sigma = inc.mean(0), np.cov(inc, rowvar=False)
    ref = np.load(ROOT / 'data' / 'COCO_30k.npz')
    fid = fid_from_stats(mu, sigma, ref['mu'], ref['sigma'])
    np.savez(Path(a.runs) / a.arm / 'inception_stats.npz', mu=mu, sigma=sigma)
    method, nfe = a.arm.rsplit('_N', 1)
    row = dict(method=method, nfe=int(nfe.split('_')[0]), arm=a.arm, fid30k=fid, clip_l14=float(clip.mean()), n=int(len(seeds)),
               seeds='%d-%d' % (seeds.min(), seeds.max()), ref='COCO_30k.npz (LD3/GAS)', time=time.strftime('%Y-%m-%d %H:%M'))
    with open(a.results, 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row))


if __name__ == '__main__':
    main()
