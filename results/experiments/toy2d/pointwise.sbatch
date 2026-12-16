#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:05:00
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --job-name=toy_pointwise
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d/logs/pointwise_%j.out
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d/logs/pointwise_%j.out
export PATH=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin:$PATH
export PYTHONPATH=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/third_party/pot${PYTHONPATH:+:$PYTHONPATH}
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d
for d in two_spirals checkerboard moons eight_gaussians; do DS=$d python3 -W ignore pointwise.py > $d/diag/pointwise.log 2>&1 || echo FAILED $d; done
echo done
