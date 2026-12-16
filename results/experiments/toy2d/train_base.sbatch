#!/bin/bash
# Train 2-D base models (flow + diffusion) for 4 datasets on one GPU, then the reference-quality check.
# Usage: sbatch train_base.sbatch [OUT_DIR]      (run from the directory containing train_base.py)
#SBATCH --job-name=toy2d_base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=toy2d_base_%j.out
#SBATCH --error=toy2d_base_%j.out
#SBATCH -A fheide
#SBATCH --nice=0
set -euo pipefail
OUT=${1:-$PWD/base_nets_$(date +%Y%m%d_%H%M)}
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python   # worldflow env (torch, numpy, matplotlib, sklearn, scipy; no POT -> scipy fallback)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi -L || true
$PY -u train_base.py --out "$OUT" --datasets moons,eight_gaussians,checkerboard,two_spirals \
    --iters 20000 --bs 4096 --lr 1e-3 --width 512 --depth 4 --ema 0.999 \
    --n-eval 5000 --n-sliced 100000 --K 1000
echo "done -> $OUT"
