#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -J expB_sit_mmd_mixed
#SBATCH --output=results/experiments/endpoint/logs/expB_sit_mmd_mixed.log
#SBATCH --error=results/experiments/endpoint/logs/expB_sit_mmd_mixed.log
# Exp. B SiT MMD with class-mixed batches: labels uniform random over 1000 classes (seed 20261215, reference_endpoint.py LABEL_SEED),
# same val noise. The default val labels (index % 1000) make the first 10 batches of 32 cover classes 0..319 only.
# 320 samples only: the FID / FD in the output are NOT meaningful (use mmd_mean / mmd_std). --no-dino skips the FD-DINOv2 scorer.
# Wall: the 10k sweep (expB_sit_10k.log) took 8615 s = 0.86 s/sample -> ~275 s for 320 plus ~2 min start-up; 45 min is generous.
# Submit from the repo root: sbatch results/experiments/endpoint/expB_sit_mmd_mixed.sbatch
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
$PY scripts/reference_endpoint.py --model sit --sigmas 0.00001,0.005,0.01,0.02,0.03,0.05 --count 320 --mmd-batches 10 --mmd-batch-size 32 \
  --labels random --no-dino --out results/experiments/endpoint/expB/sit_val10k_mmd_mixed
