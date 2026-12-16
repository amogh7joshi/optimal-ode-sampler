"""Consolidation submit: (1) calib seeds sd2/sd3 for ours MMD-only N3-6 (refs -> design -> packed 50k evals), (2) pop2 evals (seeds 50000-99999) for ours/GITS-iPNDM/iPNDM rho7 N3-6 + baseline merge."""
import argparse
import json
import math
import subprocess
from pathlib import Path

X = Path(__file__).resolve().parents[1]
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
XR = 'edm2_img512'
S = f'{XR}/scripts'
NFES = [3, 4, 5, 6]
NSH = 4
CAP_MIN = 28.0
SEEDS = {2: dict(starts='calib=5000000,val=6000000', seed=124), 3: dict(starts='calib=7000000,val=8000000', seed=125)}
BASE = ['gits_ipndm', 'ipndm_poly7']


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = X / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', f'--job-name={name}', f'--output={log}', f'--error={log}']
    if gpu:
        args.append('--gres=gpu:1')
    if dep:
        args.append('--dependency=afterok:' + ':'.join(dep))
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def shard_min(nfe):
    return (nfe * 1.73 + 24.3 + 5) * (50000 / NSH) / 1000 / 60 + 0.75


def pack(tasks, prefix, out):
    """tasks: (cmd, minutes, deps); greedy packs of <= CAP_MIN, wall = 1.3 x sum + 2."""
    ids, cur, tot, deps, k = [], [], 0.0, [], 0
    for item in tasks + [(None, 0, [])]:
        cmd, m, d = item
        if cur and (cmd is None or tot + m > CAP_MIN):
            ids.append(sbatch(f'{prefix}_{k}', math.ceil(1.3 * tot + 2), ' ; '.join(cur), sorted(set(deps)) or None))
            cur, tot, deps, k = [], 0.0, [], k + 1
        if cmd is not None:
            cur.append(cmd)
            tot += m
            deps += d
    out += ids
    return ids


def main():
    pa = argparse.ArgumentParser()
    pa.parse_args()
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    allids = []
    refs_cmd = ' ; '.join(f'{PY} {S}/oc_edm2.py refs --splits calib,val --starts {v["starts"]} --out-dir {XR}/refs_sd{sd}' for sd, v in SEEDS.items())
    refs = sbatch('cons_refs', 20, refs_cmd)
    allids.append(refs)
    ev = []
    for sd, v in SEEDS.items():
        for nfe in NFES:
            name = f'mmd_sd{sd}_N{nfe}'
            over_min = (60 + 1.256 * (nfe * call + dec + 10) + 2 * 60) / 60
            dwall = math.ceil(1.3 * (25 + over_min) + 2)
            assert dwall <= 40, dwall
            d = sbatch(f'cons_design_{name}', dwall, f'{PY} {S}/design_edm2.py --name {name} --method ours_{name} --n {nfe} --objective mmd --budget-s 1500 --seed {v["seed"]} --refs-dir {XR}/refs_sd{sd}', [refs])
            allids.append(d)
            for i in range(NSH):
                ev.append((f'{PY} {S}/oc_edm2.py shard --control {name} --shard {i} --nshards {NSH} --out {XR}/feats/ours_{name}_shard{i}.npz', shard_min(nfe), [d]))
    pack(ev, 'cons_eval_sd', allids)
    ours_pop, base_pop = [], []
    for nfe in NFES:
        for i in range(NSH):
            ours_pop.append((f'{PY} {S}/oc_edm2.py shard --control mmd_N{nfe} --shard {i} --nshards {NSH} --seed-start 50000 --suffix _pop2 --out {XR}/feats/pop2_ours_mmd_N{nfe}_shard{i}.npz', shard_min(nfe), []))
    merges = []
    for arm in BASE:
        for nfe in NFES:
            fs = [f'{XR}/feats/pop2_{arm}_n{nfe}_s{i}.npz' for i in range(NSH)]
            for i in range(NSH):
                base_pop.append((f'{PY} {S}/solvers_edm2.py shard --arm {arm} --nfe {nfe} --shard {i} --nshards {NSH} --seed-start 50000 --out {fs[i]}', shard_min(nfe), []))
            merges.append(f'{PY} {S}/solvers_edm2.py merge --arm {arm} --nfe {nfe} --seed-start 50000 --suffix _pop2 --feats {" ".join(fs)}')
    pack(ours_pop, 'cons_pop2_ours', allids)
    bids = pack(base_pop, 'cons_pop2_base', allids)
    allids.append(sbatch('cons_pop2_merge', 15, ' ; '.join(merges), bids, gpu=False))
    print(' '.join(allids))
    (X / 'logs' / 'cons_jobs.txt').write_text(' '.join(allids) + '\n')


if __name__ == '__main__':
    main()
