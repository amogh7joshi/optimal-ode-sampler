#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 02:15:00
#SBATCH -J rp_cifar10_B4_N6_s124
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/logs/cifar10_B4_N6_s124.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/logs/cifar10_B4_N6_s124.log
# Replication of overnight B4 at NFE 6 (CIFAR-10): A4 = relaxed AFS family from DPM-Solver++(3M), MMD, LR 0.5 -> B4 = energy on DINOv2+SSL, 10k bank. ~37 min per training at NFE 6.
set -e; cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
[ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/controls/cifar10_A4_N6_s124.json ] || $PY experiment/train_relaxed.py --model cifar10 --nfe 6 --seed 124 --free-s --free-rows --afs --steps 5800 --lr-scale 0.5 --init solver:dpmpp3m --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/controls/cifar10_A4_N6_s124.json
[ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/controls/cifar10_B4_N6_s124.json ] || $PY experiment/train_relaxed.py --model cifar10 --nfe 6 --seed 124 --free-s --free-rows --afs --steps 5800 --lr-scale 0.5 --init /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/controls/cifar10_A4_N6_s124.json --cost energy --features dino_ssl --bank bank10k_dino_ssl.pt --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/controls/cifar10_B4_N6_s124.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/controls/cifar10_B4_N6_s124.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/scores/cifar10_B4_N6_s124_50k.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/controls/cifar10_B4_N6_s124.json --count 10000 --noise val --no-dino --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/overnight/../replicate/scores/cifar10_B4_N6_s124_val10k.json
