#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 01:30:00
#SBATCH -J on_P_B4_s124
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/logs/P_B4_s124.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/logs/P_B4_s124.log
# Promotion of B4 (FID-10k 7.26 vs current best 8.08: >= 10%): per seed A4 (dpmpp3m init) -> B4, then FID-50k + FD-DINOv2 (seeds 0-49999) and FID-10k.
set -e; cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
[ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/controls/A4_dpm3m_lr0.5_s124.json ] || $PY experiment/train_relaxed.py --model cifar10 --nfe 4 --seed 124 --free-s --free-rows --afs --steps 5800 --lr-scale 0.5 --init solver:dpmpp3m --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/controls/A4_dpm3m_lr0.5_s124.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/controls/A4_dpm3m_lr0.5_s124.json --count 10000 --noise val --no-dino --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/scores/A4_dpm3m_lr0.5_s124_val10k.json
[ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/controls/B4_energy_bank10k_dinossl_s124.json ] || $PY experiment/train_relaxed.py --model cifar10 --nfe 4 --seed 124 --free-s --free-rows --afs --steps 5800 --lr-scale 0.5 --init /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/controls/A4_dpm3m_lr0.5_s124.json --cost energy --features dino_ssl --bank bank10k_dino_ssl.pt --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/controls/B4_energy_bank10k_dinossl_s124.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/controls/B4_energy_bank10k_dinossl_s124.json --count 10000 --noise val --no-dino --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/scores/B4_energy_bank10k_dinossl_s124_val10k.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/controls/B4_energy_bank10k_dinossl_s124.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/scores/B4_energy_bank10k_dinossl_s124_50k.json
