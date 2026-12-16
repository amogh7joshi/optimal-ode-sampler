#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH -t 10:00:00
#SBATCH --array=21-41
#SBATCH -J so_hess_N6
#SBATCH --output=results/experiments/second_order/logs/%x_%a.log
#SBATCH --error=results/experiments/second_order/logs/%x_%a.log
# Second-order analysis (scripts/hessian.py) at the N6 targets of targets.tsv (line = array index + 1): S2 optima (FINAL B ema,
# edm2 + sit), the EDM2 structure arms A1 / A2 / A3 / A4all / A4no2 at their own optima in their own coordinates, and the
# A4no2 (S2) s123 optimum also in A3 and A2 (official GS) coordinates. Exact forward-over-reverse Hessian on the 256 val noises.
# Submit from the repo root: sbatch results/experiments/second_order/run_n6.sbatch
# NOT SUBMITTED. EDM2 rows: the clamped objective has no trustworthy Hessian at finite scale (README, task 1); measured cost
# EDM2 N4 S2 (10 directions) 1.8 h; estimates N4 1.7-2.8 h, N6 4.3-7.2 h per target, ~156 GPU-h for all 42 rows.
set -e
S=results/experiments/second_order
IFS=$'\t' read -r NAME MODEL CONTROL COORDS < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $S/targets.tsv)
echo "$NAME $MODEL $CONTROL $COORDS"; nvidia-smi --query-gpu=name --format=csv,noheader
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python scripts/hessian.py --model $MODEL --control $CONTROL --coords $COORDS --out $S/out/$NAME.json
