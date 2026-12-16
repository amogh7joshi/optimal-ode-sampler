"""Pattern-filtered, lock-merged copy of score_fdcn.py. Official ADM metrics for every FlowDCN arm in flowdcn/bench/feats_adm whose shards total 50k samples (any shard count); writes flowdcn/scores_adm.json (merging previous results)."""
import fcntl
import glob
import json
import os
import re
import sys

sys.path.insert(0, 'sit_xl2/adm_eval/scripts')

import numpy as np

from adm_common import ADM_DIR, evaluator, make_evaluator

REF = 'sit_xl2/ckpt/VIRTUAL_imagenet256_labeled.npz'
F = 'flowdcn'
CACHE = f'{ADM_DIR}/ref_acts.npz'


def main(pattern):
    ev = make_evaluator()
    z = np.load(REF)
    ref_pool = np.load(CACHE)['pool']
    ref_fid, ref_sfid = evaluator.FIDStatistics(z['mu'], z['sigma']), evaluator.FIDStatistics(z['mu_s'], z['sigma_s'])
    out_path = f'{F}/scores_adm.json'
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    arms = {}
    for f in sorted(glob.glob(f'{F}/bench/feats_adm/*_shard*.npz')):
        arms.setdefault(re.sub(r'_shard\d+\.npz$', '', os.path.basename(f)), []).append(f)
    for arm, files in arms.items():
        if arm in out or pattern not in arm:
            continue
        zs = [np.load(f) for f in files]
        pool, spatial = (np.concatenate([q[k] for q in zs]) for k in ('pool', 'spatial'))
        if len(pool) != 50000:
            print('skip', arm, len(pool), flush=True)
            continue
        prec, rec = ev.compute_prec_recall(ref_pool, pool)
        out[arm] = dict(fid=evaluator.FIDStatistics(pool.mean(0), np.cov(pool, rowvar=False)).frechet_distance(ref_fid),
                        sfid=evaluator.FIDStatistics(spatial.mean(0), np.cov(spatial, rowvar=False)).frechet_distance(ref_sfid),
                        IS=ev.compute_inception_score(pool), precision=prec, recall=rec, n=len(pool), shards=len(files))
        print(arm, out[arm], flush=True)
        with open(out_path + '.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            cur = json.load(open(out_path)) if os.path.exists(out_path) else {}
            cur[arm] = out[arm]
            json.dump(cur, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
