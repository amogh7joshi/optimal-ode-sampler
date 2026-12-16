#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 02:15:00
#SBATCH -J rp_afhqv2_Bb_N4_s123
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/logs/afhqv2_Bb_N4_s123.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/logs/afhqv2_Bb_N4_s123.log
# Option (b): relaxed family (free s, free rows signed a_N, AFS) from DPM-Solver++(3M) with the B4 chain (A4 stage: MMD; then energy distance on DINOv2, existing 2k bank), LR 0.5, 5800 steps each; AFHQ/FFHQ 0.43 s/step.
set -e; cd /scratch/gpfs/FHEIDE/AJOSHI/.claude/worktrees/pixel-gap/oc; PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
[ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/controls/afhqv2_A4_N4_s123.json ] || $PY experiment/train_relaxed.py --model afhqv2 --nfe 4 --seed 123 --free-s --free-rows --afs --steps 5800 --lr-scale 0.5 --init solver:dpmpp3m --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/controls/afhqv2_A4_N4_s123.json
[ -f /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/controls/afhqv2_Bb_N4_s123.json ] || $PY experiment/train_relaxed.py --model afhqv2 --nfe 4 --seed 123 --free-s --free-rows --afs --steps 5800 --lr-scale 0.5 --init /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/controls/afhqv2_A4_N4_s123.json --cost energy --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/controls/afhqv2_Bb_N4_s123.json
$PY scripts/evaluate.py --model afhqv2 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/controls/afhqv2_Bb_N4_s123.json --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/scores/afhqv2_Bb_N4_s123_50k.json
$PY scripts/evaluate.py --model afhqv2 --control /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/controls/afhqv2_Bb_N4_s123.json --count 10000 --noise val --no-dino --out /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/pixel_gap/replicate/scores/afhqv2_Bb_N4_s123_val10k.json
