"""Running costs C5/C6/C7 on ours_mmd: lam sweep {0.1, 1, 10} (600 s N4 designs, seed 123) -> per-cost val selection inside the final designs (N4/N6, seeds 123/124, 1500 s) -> 2-shard 50k evals merged by the last shard."""
import argparse
import json
import math
from pathlib import Path

import submit_ours as so

X = Path(__file__).resolve().parents[1]
COSTS = ['C5', 'C6', 'C7']
LAMS = ['0.1', '1', '10']
NFES = [4, 6]
SEEDS = [123, 124]
NSH = 2


def design_cmd(name, nfe, cost, budget, seed, lam_flag):
    return f'{so.PY} {so.S}/design_edm2.py --name {name} --method ours_{name} --n {nfe} --objective mmd --running {cost} {lam_flag} --budget-s {budget} --seed {seed}'


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--dry', action='store_true')
    a = pa.parse_args()
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    jobs = []
    for cost in COSTS:
        sweep = []
        for lam in LAMS:
            name = f'rc_sweep_{cost}_lam{lam}'
            sweep.append((name, so.sbatch(name, 22, design_cmd(name, 4, cost, 600, 123, f'--lam-run {lam}'), dry=a.dry)))
        names = ','.join(n for n, _ in sweep)
        jobs += [j for _, j in sweep]
        for nfe in NFES:
            for seed in SEEDS:
                name = f'rc_{cost}_N{nfe}_s{seed}'
                d = so.sbatch(name, 40, design_cmd(name, nfe, cost, 1500, seed, f'--lam-select {names}'), ':'.join(j for _, j in sweep), a.dry)
                total_min = 50 * (nfe * call + dec + 5) / 60
                ewall = math.ceil(1.3 * (total_min / NSH + 0.75) + 2)
                assert ewall <= 40, (name, ewall)
                shards = [so.sbatch(f'{name}_eval{i}', ewall, f'{so.PY} {so.S}/oc_edm2.py shard --control {name} --shard {i} --nshards {NSH} --out {X}/feats/ours_{name}_shard{i}.npz', d, a.dry)
                          for i in range(NSH)]
                jobs += [d] + shards
                print(f'{name}: design {d} eval {NSH}x{ewall} min {shards}', flush=True)
    print(' '.join(jobs))
    if not a.dry:
        (X / 'running_v2' / 'jobs.txt').write_text(' '.join(jobs) + '\n')


if __name__ == '__main__':
    main()
