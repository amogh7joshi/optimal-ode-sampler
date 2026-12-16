#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=tiger-g06c1g4
#SBATCH --time=00:10:00
#SBATCH --job-name=tv_check
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm2_img512/terminal_v2/logs/check.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm2_img512/terminal_v2/logs/check.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I edm2_img512/terminal_v2/scripts/check_tv.py
