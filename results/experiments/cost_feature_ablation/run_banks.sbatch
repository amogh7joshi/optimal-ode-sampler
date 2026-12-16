#!/bin/bash
#SBATCH -A fheide
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH -t 01:10:00
#SBATCH --job-name=feat_banks
#SBATCH --output=results/experiments/cost_feature_ablation/logs/banks.log
#SBATCH --error=results/experiments/cost_feature_ablation/logs/banks.log
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler
PY=/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python
nvidia-smi -L
for m in sit edm2; do $PY scripts/make_data_bank.py --model $m; done
for f in inception clip; do $PY scripts/make_feature_bank.py --model edm2 --features $f; done
