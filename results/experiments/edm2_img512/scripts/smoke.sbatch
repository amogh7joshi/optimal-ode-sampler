#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=tiger-g06c1g4
#SBATCH -t 00:10:00
#SBATCH --output=edm2_img512/logs/smoke.log
#SBATCH --error=edm2_img512/logs/smoke.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
X=edm2_img512
/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I $X/scripts/edm2_common.py shard --preset edm2-img512-s-guid-fid --shard 0 --nshards 1 --num-images 256 --out $X/smoke/s.npz
