#!/bin/bash
#SBATCH --job-name=prices_gauss
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH -A fheide
# usage: sbatch -o LOG -e LOG prices.sbatch OUT_DIR  (submit from this folder)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python prices.py run --out "$1" --workers 64 --restarts 20
