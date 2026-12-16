#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH -J cs_equiv
#SBATCH --output=results/experiments/control_spaces/logs/equivalence_gpu.log
#SBATCH --error=results/experiments/control_spaces/logs/equivalence_gpu.log
# fp32 (TF32 off, EDM2 U-Net forced to fp32) forward + gradient equivalence of the velocity_form path against the original
# implementations on the real sit and edm2 networks: every final_ours control of the model, the training-free baselines,
# and (edm2) the historical restricted-history controls vs oc_edm2.rollout. Writes equivalence_gpu_{sit,edm2}.json.
# Submit from the repo root: sbatch results/experiments/control_spaces/equivalence_gpu.sbatch
set -e
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
for m in sit edm2; do
  $PY results/experiments/control_spaces/equivalence.py gpu --model $m
done
