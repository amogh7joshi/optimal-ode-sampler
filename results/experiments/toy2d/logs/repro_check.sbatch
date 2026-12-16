#!/bin/bash
# Frozen-copy reproduction check after the move: reruns a few moons steps in a scratch copy and compares with the kept outputs.
#SBATCH --job-name=toy2d_repro
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:05:00
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d/logs/repro_check_%j.out
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d/logs/repro_check_%j.out
set -u
E=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
export PATH=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin:$PATH
export PYTHONPATH=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/third_party/pot
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
T=$E/toy2d_repro_tmp; rm -rf $T; mkdir -p $T
cp -a $E/toy2d/*.py $E/toy2d/*.sh $E/toy2d/base512 $E/toy2d/base512_moons50k $E/toy2d/moons $T/
cd $T
python3 -c "import ot; print('POT', ot.__version__, ot.__file__)"
DS=moons ONLY=flow COSTS=dist LR=0.02 IT=1500 python3 -W ignore core.py > core_flow.txt 2>&1 &
DS=moons LR=0.01 python3 -W ignore base.py flow euler4 > b1.txt 2>&1 &
DS=moons LR=0.01 python3 -W ignore base.py diffusion ours > b2.txt 2>&1 &
DS=moons LR=0.01 python3 -W ignore base.py diffusion gs > b3.txt 2>&1 &
wait
python3 -W ignore eval10k.py assemble moons > asm.txt 2>&1
DS=moons python3 -W ignore matched_mse.py report > mm.txt 2>&1
DS=moons python3 -W ignore pointwise.py > pw.txt 2>&1
python3 - <<'PY'
import torch, json, filecmp
O='/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d/moons'
def same(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if torch.is_tensor(a): return torch.equal(a,b)
    return a==b
o=torch.load(f'{O}/ctl_flow_lr0.02_it1500.pt'); n=torch.load('moons/ctl_flow_lr0.02_it1500.pt')
print('ctl_flow identical:', same(o['dist'],n['dist']))
for m in ('flow_euler4','diffusion_ours','diffusion_gs'):
    a=torch.load(f'{O}/out/{m}.pt'); b=torch.load(f'moons/out/{m}.pt')
    print(m,'identical:', all(same(a[k],b[k]) for k in ('y','yeval','ysl')))
for f in ('w2_results.json','diag/matched_mse.md','diag/pointwise_table.md','diag/pointwise.json'):
    print(f,'identical:', filecmp.cmp(f'{O}/{f}',f'moons/{f}',shallow=False))
PY
echo repro_done
