#!/bin/bash
#SBATCH --job-name=gauss_predictions
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH -A fheide
# usage: sbatch -o LOG -e LOG gauss_predictions.sbatch OUT_DIR  (submit from this folder)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python gauss_predictions.py run --out "$1" --workers 64 --restarts 20
