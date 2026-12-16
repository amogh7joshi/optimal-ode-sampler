#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH -A fheide
#SBATCH --nice=0
export PATH=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin:$PATH
export PYTHONPATH=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/third_party/pot${PYTHONPATH:+:$PYTHONPATH}
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/toy2d
DS=$1 OMP_NUM_THREADS=1 python3 -W ignore diag.py final
