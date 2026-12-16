#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --job-name=toy_matched_mse
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d/logs/matched_mse_%j.out
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d/logs/matched_mse_%j.out
export PATH=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin:$PATH
export PYTHONPATH=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/third_party/pot${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d
for d in moons eight_gaussians two_spirals checkerboard; do for m in flow diffusion; do for s in 1 2 3; do echo "$d $m $s"; done; done; done | \
  xargs -P 20 -L 1 bash -c 'DS=$0 python3 -W ignore matched_mse.py fit $1 $2 || echo FAILED $0 $1 $2'
for d in moons eight_gaussians two_spirals checkerboard; do DS=$d python3 -W ignore matched_mse.py report > $d/diag/matched_mse.log 2>&1 || echo FAILED report $d; done
echo done
