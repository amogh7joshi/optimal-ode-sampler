#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=tiger-g06c1g4
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/logs/repro.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/logs/repro.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
E=edm_cifar
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python $E/scripts/run_arms.py --arms edm_heun:35
