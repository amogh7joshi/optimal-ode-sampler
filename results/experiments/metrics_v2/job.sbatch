#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
# sbatch -J NAME -t WALL --output=LOG --error=LOG job.sbatch COMMAND... (from a checkout of this code)
export HF_HUB_OFFLINE=1
set -ex
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python "$@"
