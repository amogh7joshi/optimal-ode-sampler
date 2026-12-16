#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=tiger-g06c1g4
#SBATCH --time=00:10:00
#SBATCH --job-name=edm2_ours_sanity
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm2_img512/logs/ours_sanity.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm2_img512/logs/ours_sanity.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I edm2_img512/scripts/sanity_ours.py
nvidia-smi --query-gpu=name,memory.used --format=csv
