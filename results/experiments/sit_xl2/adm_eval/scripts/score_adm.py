"""Official ADM metrics (FID, sFID, IS, precision, recall) for every arm with 5 ADM shards in bench/feats_adm."""
import glob
import json
import os
import re
import sys

sys.path.insert(0, 'sit_xl2/adm_eval/scripts')

import numpy as np

from adm_common import ADM_DIR, evaluator, make_evaluator

REF = 'sit_xl2/ckpt/VIRTUAL_imagenet256_labeled.npz'
FEATS = 'sit_xl2/bench/feats_adm'
CACHE = f'{ADM_DIR}/ref_acts.npz'


def ref_stats(ev):
    z = np.load(REF)
    if not os.path.exists(CACHE):
        pool, spatial = ev.read_activations(REF)
        np.savez(CACHE, pool=pool, spatial=spatial)
    c = np.load(CACHE)
    return c['pool'], evaluator.FIDStatistics(z['mu'], z['sigma']), evaluator.FIDStatistics(z['mu_s'], z['sigma_s'])


def main(part=0, nparts=1, pattern=''):
    ev = make_evaluator()
    ref_pool, ref_fid, ref_sfid = ref_stats(ev)
    arms = {}
    for f in sorted(glob.glob(f'{FEATS}/*_shard[0-9].npz')):
        arms.setdefault(re.sub(r'_shard\d+\.npz$', '', os.path.basename(f)), []).append(f)
    out = {}
    for arm, files in sorted(a for a in arms.items() if pattern in a[0])[part::nparts]:
        if len(files) != 5:
            continue
        zs = [np.load(f) for f in files]
        pool, spatial, probs = (np.concatenate([z[k] for z in zs]) for k in ('pool', 'spatial', 'probs'))
        prec, rec = ev.compute_prec_recall(ref_pool, pool)
        out[arm] = dict(fid=evaluator.FIDStatistics(pool.mean(0), np.cov(pool, rowvar=False)).frechet_distance(ref_fid),
                        sfid=evaluator.FIDStatistics(spatial.mean(0), np.cov(spatial, rowvar=False)).frechet_distance(ref_sfid),
                        IS=ev.compute_inception_score(pool), precision=prec, recall=rec, n=len(pool))
        print(arm, out[arm], flush=True)
    json.dump(out, open(f'{ADM_DIR}/scores_adm.json' if nparts == 1 else f'{ADM_DIR}/scores_adm_part{part}of{nparts}{pattern}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(*map(int, sys.argv[1:3]), *sys.argv[3:4])
