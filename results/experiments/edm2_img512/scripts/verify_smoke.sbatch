#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=tiger-g06c1g4
#SBATCH -t 00:10:00
#SBATCH --output=edm2_img512/logs/verify_smoke.log
#SBATCH --error=edm2_img512/logs/verify_smoke.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -I $X/scripts/verify_edm2.py adh --arm ours_mmd_N4 --n 320 --out $X/verify/tmp/smoke_ours_mmd_N4_0.npz
$PY -I $X/scripts/verify_edm2.py adh --arm teacher_heun63 --n 32 --out $X/verify/tmp/smoke_teacher_heun63_0.npz
$PY -I $X/scripts/verify_edm2.py panel --arms ours_mmd_N4,euler_poly7_N4 --out $X/verify/smoke_panel
$PY -I -c "
import sys;sys.path.insert(0,'$X/scripts')
import verify_edm2 as v
print(v.summarize('a',['$X/verify/tmp/smoke_ours_mmd_N4_0.npz']), v.summarize('a',['$X/verify/tmp/smoke_teacher_heun63_0.npz']))"
