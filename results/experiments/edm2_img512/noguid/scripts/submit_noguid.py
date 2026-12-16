"""Guidance-OFF EDM2-S (preset edm2-img512-s-fid): gate, refs+bank, GITS search, ours3 MMD N3-6 x seeds 123/124, classical arms; 50k evals with _noguid rows."""
import json
import math
import subprocess
from pathlib import Path

N = Path(__file__).resolve().parents[1]
X = N.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
S = 'edm2_img512/scripts'
NF = 'edm2_img512/noguid'
NFES = [3, 4, 5, 6]
ARMS = ['euler_poly7', 'ipndm_poly7', 'dpmpp3m_poly7', 'unipc3_poly7', 'gits_ipndm']
ENV = 'export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EDM2_PRESET=edm2-img512-s-fid'
JOBS = []


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = N / 'logs' / f'{name}.log'
    a = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', f'--time={int(minutes)}', f'--job-name={name}', f'--output={log}', f'--error={log}']
    if gpu:
        a += ['--gres=gpu:1', '--exclude=tiger-g06c1g4']
    if dep:
        a.append('--dependency=afterok:' + ':'.join(dep))
    a += ['--wrap', f'cd {ROOT} && {ENV} && {cmd}']
    jid = subprocess.run(a, check=True, capture_output=True, text=True).stdout.strip()
    JOBS.append(f'{jid} {name} {int(minutes)}min')
    return jid


def main():
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    # gate: Heun 32 steps (63 NFE) 50k in 10 shards, then CPU merge
    g = [sbatch(f'ng_gate_s{i}', 25, f'{PY} {S}/edm2_common.py shard --preset edm2-img512-s-fid --shard {i} --nshards 10 --out {NF}/feats/gate_s{i}.npz') for i in range(10)]
    sbatch('ng_gate_merge', 65, f'{PY} {S}/edm2_common.py merge --preset edm2-img512-s-fid --feats ' + ' '.join(f'{NF}/feats/gate_s{i}.npz' for i in range(10)), g, gpu=False)
    refs = sbatch('ng_refs', 35, f'{PY} {S}/oc_edm2.py refs --splits calib,val,test,bank')
    gits = sbatch('ng_gits', 40, f'{PY} {S}/solvers_edm2.py gits')
    for seed in (123, 124):
        for nfe in NFES:
            name = f'mmd_N{nfe}_s{seed}'
            over_min = (60 + 1.256 * (nfe * call + dec + 10) + 2 * 60) / 60
            dwall = math.ceil(1.3 * (1500 / 60 + over_min) + 2)
            assert dwall <= 40
            d = sbatch(f'ng_design_{name}', dwall, f'{PY} {S}/design_edm2.py --name {name} --method ours_{name} --n {nfe} --objective mmd --seed {seed} --budget-s 1500', [refs])
            total_min = 50 * (nfe * call + dec + 5) / 60
            k = max(1, math.ceil(total_min / 26))
            while 50000 % k:
                k += 1
            ewall = math.ceil(1.3 * (total_min / k + 0.75) + 2)
            for i in range(k):
                sbatch(f'ng_eval_{name}_s{i}', ewall, f'{PY} {S}/oc_edm2.py shard --control {name} --shard {i} --nshards {k} --suffix _noguid --seed-start 0 --out {NF}/feats/ours_{name}_shard{i}.npz', [d])
    for arm in ARMS:
        for nfe in NFES:
            wall = int((1.3 * (25 * (29 + 1.76 * nfe) + 14) + 120) / 60) + 1
            dep = [gits] if arm == 'gits_ipndm' else None
            ids = [sbatch(f'ng_{arm}_{nfe}_s{i}', wall, f'{PY} {S}/solvers_edm2.py shard --arm {arm} --nfe {nfe} --shard {i} --nshards 2 --out {NF}/feats/{arm}_n{nfe}_s{i}.npz', dep) for i in range(2)]
            sbatch(f'ng_m_{arm}_{nfe}', 65, f'{PY} {S}/solvers_edm2.py merge --arm {arm} --nfe {nfe} --suffix _noguid --feats ' + ' '.join(f'{NF}/feats/{arm}_n{nfe}_s{i}.npz' for i in range(2)), ids, gpu=False)
    (N / 'jobs.txt').write_text('\n'.join(JOBS) + '\n')
    print('\n'.join(JOBS))


if __name__ == '__main__':
    main()
