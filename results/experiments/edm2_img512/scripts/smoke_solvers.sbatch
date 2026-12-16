#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=tiger-g06c1g4
#SBATCH -t 00:10:00
#SBATCH --output=edm2_img512/logs/smoke_solvers.log
#SBATCH --error=edm2_img512/logs/smoke_solvers.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
$PY -I $X/scripts/solvers_edm2.py check
