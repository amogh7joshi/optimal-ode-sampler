#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH --output=results/experiments/second_order/logs/%x.log
#SBATCH --error=results/experiments/second_order/logs/%x.log
# Task-1 diagnostics (E4 failure) and coordinate-map checks; arguments = the python command after the interpreter.
# Submit from the repo root: sbatch -J <name> results/experiments/second_order/diag.sbatch <script> <args...>
set -e
nvidia-smi --query-gpu=name --format=csv,noheader
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python "$@"
