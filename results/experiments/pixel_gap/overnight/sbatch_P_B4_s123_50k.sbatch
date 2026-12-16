#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J on_P_B4_s123_50k
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/logs/P_B4_s123_50k.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/logs/P_B4_s123_50k.log
# Promotion of B4 (FID-10k 7.26 vs current best 8.08: >= 10%): per seed A4 (dpmpp3m init) -> B4, then FID-50k + FD-DINOv2 (seeds 0-49999) and FID-10k.
set -e; cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/controls/B4_energy_bank10k_dinossl.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/scores/B4_energy_bank10k_dinossl_50k.json
