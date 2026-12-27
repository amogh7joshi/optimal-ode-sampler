#!/bin/bash
#SBATCH --job-name=matrix_toy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=48G
#SBATCH --time=01:05:00
#SBATCH -A fheide
# usage: sbatch -o LOG -e LOG recover_toy.sbatch OUT_DIR [more recover_toy.py arguments]  (from the repository root)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python results/experiments/matrix_sanity/recover_toy.py --out "$1" --workers 36 "${@:2}"
