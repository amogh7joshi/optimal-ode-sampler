#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:45:00
#SBATCH -J refree
#SBATCH --output=results/experiments/refree_cost/logs/%x_%j.log
#SBATCH --error=results/experiments/refree_cost/logs/%x_%j.log
# Reference-free residual statistic (docs/cribs/DIRECTIVE_REFFREE_COST.md), one job per model; argument $1 = edm2 | sit.
# Submit from the repo root (the -t of the header is edm2's; sit overrides it):
#   sbatch -J refree_edm2 results/experiments/refree_cost/run.sbatch edm2 && sbatch -J refree_sit -t 02:00:00 results/experiments/refree_cost/run.sbatch sit
# Wall (estimate x 1.3, from the endpoint 50k logs: edm2 1.28 ms / guided call / sample, <= 20.5 ms decode + features / sample;
# sit 2.99 ms and 7.5 ms): edm2 ~1.9 h -> 2.5 h, sit ~1.35 h -> 1.75 h, plus the smoke step and model loads.
# Step 1 (smoke): n=64, 1 draw, sigma 1, all 7 samplers; any failure aborts the job. Its folder is deleted after.
# Step 2: n=2048, 4 draws, sigma 0.1,0.2,0.5,1,2 -> results/experiments/refree_cost/<model>/{rows.csv,meta.json}.
set -euo pipefail
M=${1:?model: edm2 or sit}
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
O=results/experiments/refree_cost
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "== $M smoke $(date +%T)"
$PY scripts/residual_stat.py --model "$M" --n 64 --draws 1 --sigmas 1 --resamples 100 --out "$O/smoke_$M" || { echo "SMOKE FAILED: $M"; exit 1; }
cat "$O/smoke_$M/rows.csv"
rm -rf "$O/smoke_$M"
echo "== $M full $(date +%T)"
$PY scripts/residual_stat.py --model "$M" --n 2048 --draws 4 --sigmas 0.1,0.2,0.5,1,2 --out "$O/$M"
echo "== $M done $(date +%T)"
