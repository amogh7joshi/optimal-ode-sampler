#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -J cs_equiv_cpu
#SBATCH --output=results/experiments/control_spaces/logs/equivalence_cpu.log
#SBATCH --error=results/experiments/control_spaces/logs/equivalence_cpu.log
# float64 CPU equivalence (toys, backbone-frame surrogates, historical S1), inclusion chains, S2 training trajectory,
# and fp32 CPU checks on the real sit / edm2 networks (small batch). Writes equivalence_cpu.json.
# Submit from the repo root: sbatch results/experiments/control_spaces/equivalence_cpu.sbatch
set -e
export OMP_NUM_THREADS=16 PYTHONPATH=third_party/pot
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python results/experiments/control_spaces/equivalence.py cpu
