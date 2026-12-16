#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 34:00:00
#SBATCH -J pg_cifar10_b256x10_N4_s125
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/cifar10_b256x10_N4_s125.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/logs/cifar10_b256x10_N4_s125.log
set -e; cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
[ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_b256x10_N4_s125.json ] || $PY scripts/train.py --model cifar10 --nfe 4 --seed 125 --steps 58000 --batch 256 --checkpoints 5800,11600,29000,58000 --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_b256x10_N4_s125.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_b256x10_N4_s125.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_b256x10_N4_s125_50k.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_b256x10_N4_s125_step5800.json --count 10000 --noise val --no-dino --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_b256x10_N4_s125_step5800_val10k.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_b256x10_N4_s125_step11600.json --count 10000 --noise val --no-dino --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_b256x10_N4_s125_step11600_val10k.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_b256x10_N4_s125_step29000.json --count 10000 --noise val --no-dino --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_b256x10_N4_s125_step29000_val10k.json
$PY scripts/evaluate.py --model cifar10 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/controls/cifar10_b256x10_N4_s125_step58000.json --count 10000 --noise val --no-dino --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/scores/cifar10_b256x10_N4_s125_step58000_val10k.json
