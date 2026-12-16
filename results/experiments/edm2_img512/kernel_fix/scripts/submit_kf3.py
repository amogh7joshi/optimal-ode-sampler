"""K: mmd3n designs (kf3_N<n>_s<seed>, N4/N6 x seeds 123/124, --variants) -> 50k eval of <name>_final only; one analysis job per N depending on that N's designs."""
import json
import math
import subprocess
from pathlib import Path

KF = Path(__file__).resolve().parents[1]
X = KF.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
S = 'edm2_img512/scripts'
K = 'edm2_img512/kernel_fix/scripts'
SEEDS = [123, 124]
NFES = [4, 6]
ANA_MIN = 40


def sbatch(log, name, minutes, cmd, dep=None):
    args = ['sbatch', '--parsable', '-A', 'fheide', '--gres=gpu:1', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}',
            f'--job-name={name}', f'--output={log}', f'--error={log}']
    if dep:
        args.append(f'--dependency=afterok:{dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def main():
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    lines, gpu_min = [], 0.0
    for nfe in NFES:
        designs = []
        for sd in SEEDS:
            name = f'kf3_N{nfe}_s{sd}'
            d = sbatch(KF / 'logs' / f'{name}.log', f'kf_{name}', 39,
                       f'{PY} -I {S}/design_edm2.py --name {name} --method ours_{name} --n {nfe} --objective mmd3n --seed {sd} --budget-s 1500 --mb 32 --init ddim --variants')
            designs.append(d)
            total = 50 * (nfe * call + dec + 5) / 60
            k = 2
            ewall = math.ceil(1.3 * (total / k + 0.75) + 2)
            ev = [sbatch(KF / 'logs' / f'{name}_final_eval{i}.log', f'kfv_{name}_{i}', ewall,
                         f'{PY} -I {S}/oc_edm2.py shard --control {name}_final --shard {i} --nshards {k} --out {X}/feats/ours_{name}_final_shard{i}.npz', d) for i in range(k)]
            gpu_min += 30 + total * 1.1
            lines.append(f'{name} design {d} eval {" ".join(ev)} (walls 39 / {ewall} min)')
        a = sbatch(KF / 'logs' / f'analysis_N{nfe}.log', f'kfa_N{nfe}', ANA_MIN, f'{PY} -I {K}/kernel_analysis.py --n {nfe}', ':'.join(designs))
        gpu_min += 25
        lines.append(f'analysis_N{nfe} {a} after designs {" ".join(designs)} (wall {ANA_MIN} min)')
    lines.append(f'GPU-h estimate (design ~30 min actual, eval from measured throughput, analysis ~25 min): {gpu_min / 60:.1f}')
    (KF / 'jobs.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
