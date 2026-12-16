#!/bin/bash
# core.py fit with the original thread count (run_ds.sh: OMP_NUM_THREADS=4) to test bit-identity of the moons flow control.
#SBATCH --job-name=toy2d_repro_core
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:05:00
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d/logs/repro_core_threads_%j.out
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d/logs/repro_core_threads_%j.out
E=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
export PATH=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin:$PATH
export PYTHONPATH=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/third_party/pot
cd $E/toy2d_repro_tmp && lscpu | grep "Model name"
DS=moons ONLY=flow COSTS=dist LR=0.02 IT=1500 OMP_NUM_THREADS=4 python3 -W ignore core.py > core_flow_t4.txt 2>&1
python3 - <<'PY'
import torch
o=torch.load('../toy2d/moons/ctl_flow_lr0.02_it1500.pt')['dist']; n=torch.load('moons/ctl_flow_lr0.02_it1500.pt')['dist']
print('ctl_flow identical (4 threads):', all(torch.equal(o[k],n[k]) for k in o), {k:(o[k]-n[k]).abs().max().item() for k in o})
PY
