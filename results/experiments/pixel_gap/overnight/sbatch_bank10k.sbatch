#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -J on_bank10k
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/logs/bank10k.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/logs/bank10k.log
# Branch B1/B3 banks: 8000 more EDM Heun-500 teacher samples (historical script, seeds 4002000-4009999) + features; images deleted after.
set -e
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
$PY edm_cifar/scripts/make_refs_edm.py --splits bank --seed-offset 2000 --n 8000 --out-dir /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/teacher_extra
cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc
$PY experiment/make_bank10k.py --extra /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/teacher_extra/bank.pt
