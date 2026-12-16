"""Submit FID-50k (2 shards, structure.py shard, seeds 0-49999) at the FID-10k argmin sigma_N of one seed (c1 row computed in numpy). Usage: argmin50k.py SEED."""
import json
import subprocess
import sys
from pathlib import Path

R = '.'
E = Path(R) / 'final_ours/analysis/E4b'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
seed = int(sys.argv[1])
f10 = {}
for f in (E / 'parts').glob(f'fid10k_s{seed}_c*.json'):
    f10.update(json.load(open(f)))
s = min(f10.values(), key=lambda r: r['fid10k'])['sigma_N']
p = json.load(open(f'{R}/final_ours/edm2/controls/finB_N4_s{seed}_ema.json'))
a, B = list(p['a']), [list(r) for r in p['B']]
a[-1] = s
B[-1][-1] = 1 - s / a[0] - sum(B[-1][:-1])
c = dict(p, a=a, B=B, name=f'e4b_N4_s{seed}_fid10kmin', method=f'ours_e4b_N4_s{seed}_fid10kmin', sigma_N_override=s, convention='c1')
json.dump(c, open(E / 'controls' / f"{c['name']}.json", 'w'), indent=1)
ids = []
for i in range(2):
    n = f'e4b_50k_s{seed}_fid10kmin_{i}'
    log = E / 'logs' / f'{n}.log'
    cmd = (f"cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {PY} {R}/edm2_img512/structure/scripts/structure.py shard --name {c['name']} "
           f"--shard {i} --nshards 2 --num-images 50000 --seed-start 0 --suffix _50k --ctl-dir {E / 'controls'} --results {E / 'results50k.jsonl'}")
    ids.append(subprocess.run(['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', '--time=45', '--nice=0', '--gres=gpu:1', f'--job-name={n}',
                               f'--output={log}', f'--error={log}', '--wrap', cmd], check=True, capture_output=True, text=True).stdout.strip())
print(seed, 'argmin sigma', s, 'fid10k', min(r['fid10k'] for r in f10.values()), 'n points', len(f10), 'jobs', ids, flush=True)
