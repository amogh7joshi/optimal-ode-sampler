#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH -t 10:00:00
#SBATCH --array=0-11
#SBATCH -J so_scaled_N4
#SBATCH --output=results/experiments/second_order/logs/%x_%a.log
#SBATCH --error=results/experiments/second_order/logs/%x_%a.log
# EDM2 N4 curvature at a stated scale (scripts/hessian.py --scaled-radii; hessian.scaled_curvature): quadratic fit of the 256-val
# objective over spheres of radius r = 1e-2 and 5e-2 in own coordinates. Rows (scaled_targets.tsv, line = index + 1): FINAL B
# S2 optima s123-125 (0-5); the structure study's A4no2 s123 point in S2, A3 (GS tableau) and A2 (official GS raw) coordinates
# (6-11), the clean GS-coordinates test (A3 vs A2: same class and point, different coordinates). NOT SUBMITTED.
# Measured 37.8 s per J evaluation (256 val, batch 16): S2 d=10 221 evals = 2.3 h per radius; A3 / A2 d=18 685 evals = 7.2 h.
# Rows 0-1 are done (out/scaled_S2_edm2_N4_s123_r*.json); rows 2-11 = ~43 GPU-h.
# Submit from the repo root: sbatch results/experiments/second_order/run_scaled.sbatch
set -e
S=results/experiments/second_order
IFS=$'\t' read -r NAME CONTROL COORDS SYSTEM R < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $S/scaled_targets.tsv)
echo "$NAME $CONTROL $COORDS $SYSTEM $R"; nvidia-smi --query-gpu=name --format=csv,noheader
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python scripts/hessian.py --model edm2 --control $CONTROL --coords $COORDS --scaled-systems $SYSTEM --scaled-radii $R --out $S/out/$NAME.json
