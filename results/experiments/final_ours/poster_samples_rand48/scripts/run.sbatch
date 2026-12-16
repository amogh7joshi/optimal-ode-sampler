#!/bin/bash
#SBATCH -A fheide
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=120
#SBATCH --job-name=poster_rand48
#SBATCH --exclude=tiger-g06c1g4
#SBATCH --output=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/final_ours/poster_samples_rand48/logs/poster_samples.log
#SBATCH --error=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/final_ours/poster_samples_rand48/logs/poster_samples.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I -u"
$PY final_ours/poster_samples_rand48/scripts/edm2.py
$PY final_ours/poster_samples_rand48/scripts/sit.py
$PY final_ours/poster_samples_rand48/scripts/merge.py
$PY final_ours/poster_samples_rand48/scripts/edm2_heun32.py
$PY final_ours/poster_samples_rand48/scripts/panel.py
