#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 00:55:00
#SBATCH -J pg_cifar10_lpipsmmd_N4_s124
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/cifar10_lpipsmmd_N4_s124.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/cifar10_lpipsmmd_N4_s124.log
set -e; cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
[ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_lpipsmmd_N4_s124.json ] || $PY scripts/train.py --model cifar10 --nfe 4 --seed 124 --steps 5800 --objective lpips_mmd  --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_lpipsmmd_N4_s124.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_lpipsmmd_N4_s124.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_lpipsmmd_N4_s124_50k.json
