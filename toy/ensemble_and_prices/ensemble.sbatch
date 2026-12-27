#!/bin/bash
#SBATCH --job-name=ensemble_2d
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH -A fheide
# usage: sbatch -o LOG -e LOG ensemble.sbatch OUT_DIR  (submit from this folder)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
{
for t in ring8 uneven3; do
  echo "--target $t --reference"
  for n in 2 3 4; do for o in paired trajectory mmd energy; do echo "--target $t --nfe $n --objective $o"; done; done
  for s in endpoint placement positions first_sum all_sums full_linear; do for o in mmd energy; do echo "--target $t --nfe 3 --objective $o --space $s"; done; done
done
} | xargs -P 16 -I{} sh -c "$PY ensemble.py {} --out $1 || echo FAILED {}"
