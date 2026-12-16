#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH --array=0-1
#SBATCH -J batch_std
#SBATCH --output=results/experiments/endpoint/logs/batch_std_%a.log
#SBATCH --error=results/experiments/endpoint/logs/batch_std_%a.log
# Batch-to-batch std of dJ/dt_N (S2) at the conventional endpoint: scripts/endpoint_sensitivity.py --n 256 --batch-size 32 on every
# fixed-endpoint (A2) control. Array task 0 = edm2, 1 = sit. Submit from the repo root: sbatch results/experiments/endpoint/batch_std.sbatch
# Wall: the existing full-n sens runs took 6310 s (24 edm2 controls) and 6467 s (27 sit); the batches add one more pass each (~2x),
# so ~3.5 h per task; the *_A2_st600 controls (listed whether or not they exist yet; missing ones are skipped) add <= ~0.7 h.
# Output: results/experiments/endpoint/sens_batch/<control name>.json (rerun resumes: outputs newer than their control are kept).
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
E=results/experiments/endpoint
MODELS=(edm2 sit)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $E/sens_batch
NAMES=()
for f in $E/controls/${M}_N*_s12[345]_A2.json; do NAMES+=("$(basename $f .json)"); done
for N in 16 24 32; do for S in 123 124 125; do NAMES+=("${M}_N${N}_s${S}_A2_st600"); done; done
for name in "${NAMES[@]}"; do
  c=$E/controls/$name.json; o=$E/sens_batch/$name.json
  if [ ! -f "$c" ]; then echo "SKIPPED (control does not exist yet): $name"; continue; fi
  if [ -f "$o" ] && [ "$o" -nt "$c" ]; then echo "SKIPPED (done): $name"; continue; fi
  echo "== $name $(date +%T)"
  $PY scripts/endpoint_sensitivity.py --model $M --control $c --n 256 --batch-size 32 --out $o | cut -c1-300
done
echo "done $(date +%T)"
