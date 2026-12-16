#!/bin/bash
# Step 2 for one dataset (CPU): ours + 16 baseline samplers, then exact W2 (n=10k, POT) / sliced W2 (n=100k), then assemble.
# Usage: sbatch -J toy2_$DS -o toy2_$DS_%j.out toy_step2.sbatch DS   (run from this directory). For moons, nets are chosen by pick_moons.py first.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -A fheide
#SBATCH --nice=0
set -uo pipefail
DS=$1
export PATH=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin:$PATH
export PYTHONPATH=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/third_party/pot${PYTHONPATH:+:$PYTHONPATH}
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d
if [ "$DS" = moons ]; then python3 -u pick_moons.py || exit 1; fi
bash run_ds.sh $DS
python3 -u eval10k.py solve $DS 16
python3 -u eval10k.py assemble $DS
echo "step2 done $DS"
